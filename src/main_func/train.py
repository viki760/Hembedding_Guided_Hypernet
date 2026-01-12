import argparse
import logging
from contextlib import contextmanager
from copy import deepcopy
from typing import List

import hydra
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import torch.optim as optim
from src.models import CustomedMainNet
from src.utils import CosineSchedule
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.optim.optimizer import Optimizer
from tqdm import tqdm

from .test import test_on_single_task
from metrics.online_embedding import Hembedding as Hemb
from src.models.fc_decoder import EmbDecoder

logger = logging.getLogger(__name__)


@contextmanager
def debug_bn(mnet):
    print(
        f"before - task0: {mnet.task_0_bn1_running_mean} -- task1: {mnet.task_1_bn1_running_mean}"
    )
    yield
    print(
        f"after - task0: {mnet.task_0_bn1_running_mean} -- task1: {mnet.task_1_bn1_running_mean}"
    )


@contextmanager
def manage_optimizers(clear_before: list[Optimizer], step_after: list[Optimizer]):
    for optimizer in clear_before:
        optimizer.zero_grad()

    yield

    for optimizer in step_after:
        optimizer.step()


def train(
    args: argparse.Namespace,
    mnet: CustomedMainNet,
    hnet: nn.Module,
    task_id: int,
    task_embs: List[torch.Tensor],
    train_dataloader: torch.utils.data.DataLoader,
    test_dataloader: torch.utils.data.DataLoader,
    emb_reg: bool = False
):
    logger.info(f"=====task_id: {task_id} training start=====")

    if emb_reg:

        args.cfg.emb_reg.temb_size = args.cfg.model.task_emb_dim

        emb_data = {'X':[], 'T':[]}
        len_data = 0
        for batch_idx, (images, labels) in enumerate(train_dataloader):
            if len_data >= args.cfg.emb_reg.emb_data_size:
                print(f'Batch read:{batch_idx}')
                break
            emb_data['X'].append(images)
            emb_data['T'].append(labels)
            len_data += len(images)
        
        emb_data['X'] = torch.cat(emb_data['X'], dim=0).to(args.cfg.device)
        emb_data['T'] = torch.cat(emb_data['T'], dim=0).to(args.cfg.device)

        guide_emb = Hemb.get_Hembedding(args.cfg.emb_reg, cur_data=emb_data, pre_embs=task_embs[:task_id], hnet=hnet, mnet=mnet, device=args.cfg.device, tensorboard=False)
        print('guide_emb:')
    
        hidden_dim = hnet.get_hidden_dim(task_embs[0])
        logger.info('Hidden dim for task %d: %s' % (task_id, str(hnet.get_hidden_dim(task_embs[0], size_only=False))))
        decoder = EmbDecoder(hidden_dim=hidden_dim, emb_dim=args.cfg.model.task_emb_dim).to(args.cfg.device)
        decoder_optimizer = optim.Adam(decoder.parameters(), lr=args.cfg.emb_reg.emb_lr)

    current_emb = task_embs[task_id].requires_grad_(True)

    prev_hnet = deepcopy(hnet).eval()  # no grad in forward()
    prev_weights = [prev_hnet(task_embs[i]) for i in range(task_id)]  # [0, task_id - 1]
    del prev_hnet

    for model in [mnet, hnet]:
        model.train()

    task_criterion = nn.CrossEntropyLoss()

    hnet_optimizer = get_optimizer(args, hnet.parameters())
    hnet_lr_scheduler_list = get_scheduler(args, hnet_optimizer)
    current_emb_optimizer = get_optimizer(args, [current_emb])
    current_emb_lr_scheduler_list = get_scheduler(args, current_emb_optimizer)

    global_step = 0
    for epoch in range(args.cfg.learning.epoch):
        logger.info(f"task_id: {task_id} -- epoch: {epoch}")

        # start of epoch
        for batch_idx, (images, labels) in enumerate(
            tqdm(train_dataloader, desc=f"task_id: {task_id}; epoch: {epoch}", unit="batch")
        ):
            images, labels = images.to(args.cfg.device), labels.to(args.cfg.device)

            global_step += 1

            ########################
            ### Loss Computation ###
            ########################
            # total loss = loss_task + args.cfg.beta * loss_reg

            current_emb_optimizer.zero_grad()
            hnet_optimizer.zero_grad()

            # 1. compute task loss
            with mnet.use_weights(task_id=task_id, weights=hnet(current_emb), training=True):
                # with debug_bn(mnet=mnet):
                Y_hat_logits = mnet(images)
                loss_task = task_criterion(Y_hat_logits, labels)

                # entropy loss
                # loss_task += torch.distributions.Categorical( logits=Y_hat_logits ).entropy().mean() * 0.1

                loss_task.backward() # grad: current_emb, hnet
            
            # 1.1 compute embedding loss
            if emb_reg:
                decoder.train()
                with manage_optimizers(
                    clear_before=[decoder_optimizer],
                    step_after=[decoder_optimizer],
                ):
                    hidden_emb = hnet.forward(current_emb, emb_reg=True).view(-1) #! flattened to fit into FC (may be modified in later trials)
                    decode_emb = decoder.forward(hidden_emb)

                    cosine_sim = F.cosine_similarity(decode_emb, guide_emb, dim=0)
                    loss_emb = 1 - cosine_sim

                    loss_emb = min(args.cfg.emb_reg.emb_beta * task_id, 1.0) * loss_emb
                    loss_emb.backward() # grad: current_emb, hnet, decoder
        
            
            logger.debug(f"loss_task: {loss_task.item()}")
            args.tb_logger.add_scalar(f"Task_{task_id}/Loss/task_loss", loss_task.item(), global_step, )

            # 2. compute regularization loss
            if task_id > 0:
                trial_hnet = deepcopy(hnet).train()

                # 2.1 get delta_theta (candidate update)
                for param, new_param in zip(hnet.parameters(), trial_hnet.parameters()):
                    assert param.grad is not None
                    new_param.grad = param.grad.clone()

                trial_hnet_optimizer = get_optimizer(args, trial_hnet.parameters())
                trial_hnet_optimizer.load_state_dict(hnet_optimizer.state_dict())
                trial_hnet_optimizer.step()

                # 2.2 compute reg loss
                with manage_optimizers(
                    clear_before=[trial_hnet_optimizer],
                    step_after=[],
                ):
                    loss_reg = args.cfg.model.beta * compute_regularization_loss(
                        args, task_id, task_embs, prev_weights, trial_hnet
                    )
                    loss_reg.backward() # grad: trial_hnet

                logger.debug(f"loss_reg: {loss_reg.item()}")
                args.tb_logger.add_scalar(f"Task_{task_id}/Loss/loss_reg", loss_reg.item(), global_step)

                # 2.3 transfer grad of trial_hnet to hnet
                cnt = 0
                total_abs_hnet_grad = 0
                total_abs_trial_hnet_grad = 0
                for param, trial_param in zip(
                    hnet.parameters(), trial_hnet.parameters()
                ):
                    # all are leaf nodes, requires_grad=True
                    with torch.no_grad():
                        portion = param / trial_param
                    param.grad += trial_param.grad * portion

                    total_abs_hnet_grad += param.grad.abs().sum()
                    total_abs_trial_hnet_grad += trial_param.grad.abs().sum()
                    cnt += np.prod(trial_param.shape)

                args.tb_logger.add_scalar(f"Task_{task_id}/Gradient/avg_abs_hnet_grad",
                                          total_abs_hnet_grad / cnt, global_step)
                args.tb_logger.add_scalar(f"Task_{task_id}/Gradient/avg_abs_trial_hnet_grad",
                                          total_abs_trial_hnet_grad / cnt, global_step)

                del trial_hnet, trial_hnet_optimizer
            
            # 3. update hnet by  `loss_task + args.cfg.beta * loss_reg`
            hnet_optimizer.step()

            current_emb_optimizer.step()

            # end of batch

            # test_acc = test_on_single_task( args, mnet, hnet, task_id, task_embs[task_id], test_dataloader,
            #     sample_test_batch=10, )

            if args.cfg.break_on_batch != -1 and batch_idx == args.cfg.break_on_batch:
                break

            if args.cfg.dry_run:
                break
        # end of epoch

        test_acc = test_on_single_task(
            args, mnet, hnet, task_id, current_emb, test_dataloader
        )
        args.tb_logger.add_scalar(f"Task_{task_id}/Test/accuracy", test_acc, epoch)

        # update lr
        scheduler: ReduceLROnPlateau | LambdaLR
        for scheduler in hnet_lr_scheduler_list + current_emb_lr_scheduler_list:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(test_acc)
            else:
                scheduler.step()

        if args.cfg.dry_run:
            break

    # end of training
    logger.info(f"=====task_id: {task_id} training end=====")
    current_emb.requires_grad_(False)


def compute_regularization_loss(args, task_id, task_embs, prev_weights, trial_hnet):
    # must require_grad=True, or it won't track grad operations and grad_fn will be None
    loss_reg = torch.tensor(0.0).to(args.cfg.device).requires_grad_(True)

    if task_id == 0:
        return loss_reg

    for i in range(task_id):
        prev_emb = task_embs[i]
        # weights_i_prev = prev_hnet(prev_emb)
        weights_i_prev = prev_weights[i]

        weights_i = trial_hnet(prev_emb)
        for key in weights_i.keys():
            key: str
            if key.count("fc.") > 0:
                continue
            tmp = (weights_i[key] - weights_i_prev[key]).pow(2).sum()
            loss_reg = loss_reg + tmp
    return loss_reg / task_id


def stats_grad(net):
    cnt_total_params = 0
    cnt_require_grad = 0
    cnt_no_grad = 0
    for param in net.parameters():
        cnt_total_params += 1
        if not param.requires_grad:
            continue
        cnt_require_grad += 1
        if param.grad is None:
            # continue
            # assert param.grad is not None
            cnt_no_grad += 1
    print(
        f"cnt_total_params: {cnt_total_params}; cnt_require_grad: {cnt_require_grad}; cnt_no_grad: {cnt_no_grad}"
    )


def get_optimizer(args, parameters) -> Optimizer:
    # optimizer = torch.optim.Adam(
    #     model.parameters(), lr=lr, betas=[adam_beta1, 0.999], weight_decay=weight_decay
    # )
    optimizer = hydra.utils.instantiate(args.cfg.learning.optimizer, parameters)
    # optimizer = torch.optim.SGD(model.parameters(), lr=args.cfg.learning.lr)
    return optimizer


def get_scheduler(args, optimizer) -> List[torch.optim.lr_scheduler.LRScheduler]:
    scheduler_list = []
    if not args.cfg.learning.enable_scheduler:
        return scheduler_list
    # scheduler_list = [torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_max=200)]
    # scheduler_list = [CosineSchedule(optimizer, K=20)]
    scheduler_list.append(
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            "max",
            factor=np.sqrt(0.1),
            patience=5,
            min_lr=0.5e-6,
            cooldown=0,
        )
    )

    def lambda_lr(epoch):
        """Multiplicative Factor for Learning Rate Schedule.

        Computes a multiplicative factor for the initial learning rate based
        on the current epoch. This method can be used as argument
        ``lr_lambda`` of class :class:`torch.optim.lr_scheduler.LambdaLR`.

        The schedule is inspired by the Resnet CIFAR-10 schedule suggested
        here https://keras.io/examples/cifar10_resnet/.

        Args:
            epoch (int): The number of epochs

        Returns:
            lr_scale (float32): learning rate scale
        """
        lr_scale = 1.0
        if epoch > 180:
            lr_scale = 0.5e-3
        elif epoch > 160:
            lr_scale = 1e-3
        elif epoch > 120:
            lr_scale = 1e-2
        elif epoch > 80:
            lr_scale = 1e-1
        return lr_scale

    # scheduler_list.append(torch.optim.lr_scheduler.LambdaLR(optimizer, lambda_lr))

    return scheduler_list
