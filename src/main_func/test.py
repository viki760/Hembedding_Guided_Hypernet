import argparse
import itertools
import logging
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models import CustomedMainNet
from src.utils import timer_decorator
from torch.distributions import Categorical
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


# https://pytorch.org/docs/stable/notes/autograd.html#grad-modes
@torch.inference_mode()
def test_on_single_task(
    args: argparse.Namespace,
    mnet: CustomedMainNet,
    hnet: nn.Module,
    task_id: int,
    current_emb: torch.Tensor,
    test_dataloader: torch.utils.data.DataLoader,
    sample_test_batch: int = -1,
) -> float:
    for model in [mnet, hnet]:
        model.eval()

    logger.info(f"****test start on task_id: {task_id}****")

    sample_test_batch_cnt = 0
    acc = 0
    with mnet.use_weights(task_id=task_id, weights=hnet(current_emb), training=False):
        for images, labels in tqdm(
            test_dataloader, desc=f"testing task_id: {task_id}", unit="batch"
        ):
            images, labels = images.to(args.cfg.device), labels.to(args.cfg.device)

            Y_hat_logits = mnet(images)
            Y_hat = Y_hat_logits.argmax(dim=1)
            acc += (Y_hat == labels).sum().item()

            if sample_test_batch != -1:
                sample_test_batch_cnt += 1
                if sample_test_batch == sample_test_batch_cnt:
                    break

            if args.cfg.dry_run:
                break

    test_acc = acc / len(test_dataloader.dataset)
    if sample_test_batch != -1:
        test_acc = acc / (test_dataloader.batch_size * sample_test_batch)

    logger.info(
        f"****test end on task_id: {task_id}**** test acc: {test_acc * 100:.2f}%"
    )

    for model in [mnet, hnet]:
        model.train()

    return test_acc


@timer_decorator
@torch.inference_mode()
def test_on_all_tasks(
    args: argparse.Namespace,
    mnet: CustomedMainNet,
    hnet: nn.Module,
    task_embs: List[torch.Tensor],
    test_dataloader_list: list[torch.utils.data.DataLoader],
    max_task_id: Optional[int] = None,
) -> list[float]:
    logger.info(
        f"****testing all tasks (0~{max_task_id or (len(task_embs) - 1)}) start****"
    )

    if max_task_id is not None:
        task_embs = task_embs[: max_task_id + 1]
        test_dataloader_list = test_dataloader_list[: max_task_id + 1]

    test_acc_list = []
    for task_id, current_emb in enumerate(task_embs):
        test_dataloader = test_dataloader_list[task_id]
        test_acc = test_on_single_task(
            args, mnet, hnet, task_id, current_emb, test_dataloader
        )
        test_acc_list.append(test_acc)

        if args.cfg.dry_run:
            break
    logger.info("testing all tasks end")

    logger.info(f"test_acc_list: {test_acc_list}")
    logger.info(f"test_acc_list avg: {sum(test_acc_list) / len(test_acc_list)}")
    return test_acc_list


@timer_decorator
@torch.inference_mode()
def test_on_all_tasks_without_task_id(
    args: argparse.Namespace,
    mnet: CustomedMainNet,
    hnet: nn.Module,
    task_embs: List[torch.Tensor],
    test_dataloader_list: list[DataLoader],
    max_task_id: Optional[int] = None,
) -> list[float]:
    if max_task_id is not None:
        task_embs = task_embs[: max_task_id + 1]
        test_dataloader_list = test_dataloader_list[: max_task_id + 1]

    logger.info(
        f"****testing without task_id on (0~{len(task_embs) - 1} tasks start****"
    )

    for model in [mnet, hnet]:
        model.eval()

    weights_list = [
        hnet(current_task_embedding) for current_task_embedding in task_embs
    ]

    test_acc_list = []
    task_id_pred_acc_list = []
    for task_id, test_dataloader in enumerate(
        tqdm(
            test_dataloader_list,
            desc=f"Enumerating all test_dataloaders...",
            unit="test_dataloader",
        )
    ):
        test_acc, task_id_pred_acc = test_on_single_task_without_task_id(
            args, mnet, hnet, task_id, test_dataloader, weights_list
        )
        test_acc_list.append(test_acc)
        task_id_pred_acc_list.append(task_id_pred_acc)

        if args.cfg.dry_run:
            break
    logger.info("testing all tasks without task_id end")

    logger.info(f"test_acc_list(without task_id): {test_acc_list}")
    logger.info(f"test_acc_list(without task_id) avg: {sum(test_acc_list) / len(test_acc_list)}")

    logger.info(f"task_id_pred_acc_list: {task_id_pred_acc_list}")
    logger.info(
        f"task_id_pred_acc_list avg: {sum(task_id_pred_acc_list) / len(task_id_pred_acc_list)}"
    )
    return test_acc_list


@torch.inference_mode()
def test_on_single_task_without_task_id(
    args: argparse.Namespace,
    mnet: CustomedMainNet,
    hnet: nn.Module,
    gt_task_id: int,
    test_dataloader: torch.utils.data.DataLoader,
    weights_list: list[torch.Tensor],
    *,
    sample_test_batch: int = -1,
) -> float:
    for model in [mnet, hnet]:
        model.eval()

    logger.info(f"****test start on task_id: {gt_task_id}****")

    task_num = len(weights_list)
    test_sample_num = len(test_dataloader.dataset)
    entropies = torch.zeros(task_num, test_sample_num)

    fn_entropy = lambda logits: Categorical(logits=logits).entropy()
    sample_test_batch_cnt = 0
    acc = 0
    task_id_pred_acc = 0.0
    for images, labels in tqdm(
        test_dataloader,
        desc=f"testing on test_dataloader of task {gt_task_id}",
        unit="batch",
    ):
        batch_size = len(images)
        assert batch_size == len(labels)

        entropies_list = []
        logits_list = []
        for current_task_id, current_mnet_weight in enumerate(
            tqdm(weights_list, desc=f"Trial on weights...")
        ):
            with mnet.use_weights(
                task_id=current_task_id, weights=current_mnet_weight, training=False
            ):
                images, labels = images.to(args.cfg.device), labels.to(args.cfg.device)

                Y_hat_logits = mnet(images)

                entropies_list.append(fn_entropy(Y_hat_logits))
                logits_list.append(Y_hat_logits)

                if args.cfg.dry_run:
                    break

        # task_num * [bs] -> [bs, task_num] -> [bs]
        inferred_task_id: torch.Tensor = torch.argmin(
            torch.stack(entropies_list, dim=1), dim=1
        )
        assert (
            len(inferred_task_id.shape) == 1 and inferred_task_id.shape[0] == batch_size
        )

        # task_num * [bs, num_classes] -> [bs, task_num, num_classes] -> (bs, num_classes)
        # inferred_logits = torch.stack(logits_list, dim=1)[
        #     :, inferred_task_id, :
        # ]
        # assert (
        #     len(inferred_logits.shape) == 2 and inferred_logits.shape[0] == batch_size
        # )
        inferred_logits = torch.stack(logits_list, dim=1).gather(
            1, inferred_task_id.view(-1, 1, 1).expand(-1, -1, logits_list[0].shape[1])
        )
        assert (
            len(inferred_logits.shape) == 3
            and inferred_logits.shape[0] == batch_size
            and inferred_logits.shape[1] == 1
        )
        inferred_logits = inferred_logits.squeeze(1)
        assert (
            len(inferred_logits.shape) == 2 and inferred_logits.shape[0] == batch_size
        )

        Y_hat = inferred_logits.argmax(dim=1)
        acc += (Y_hat == labels).sum().item()

        task_id_pred_acc += torch.sum(inferred_task_id == gt_task_id).item()

        if sample_test_batch != -1:
            sample_test_batch_cnt += 1
            if sample_test_batch == sample_test_batch_cnt:
                break

        if args.cfg.dry_run:
            break

    test_acc = acc / len(test_dataloader.dataset)
    task_id_pred_acc = task_id_pred_acc / len(test_dataloader.dataset)
    if sample_test_batch != -1:
        test_acc = acc / (test_dataloader.batch_size * sample_test_batch)

    logger.info(
        f"****test end on task_id: {gt_task_id}**** test acc: {test_acc * 100:.2f}%"
    )

    for model in [mnet, hnet]:
        model.train()

    return test_acc, task_id_pred_acc
