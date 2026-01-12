import logging
import os
from argparse import Namespace
from os import path

import torch
from lightning.fabric import seed_everything
from src.data.split_cifar import SplitCIFARDataModule
from src.data.split_imagenet_r import SplitImageNetRDataModule
from src.main_func.test import test_on_all_tasks, test_on_all_tasks_without_task_id
from src.main_func.train import train
from src.models import get_hnet_model, get_mnet_model, init_network_weights
from tqdm import tqdm

logger = logging.getLogger(__name__)

torch.set_float32_matmul_precision("medium")
torch.use_deterministic_algorithms(True, warn_only=False)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def main(args: Namespace):
    seed_everything(args.cfg.seed, workers=True)  # instead of torch.manual_seed(...)
    # fabric = L.Fabric(devices=1)
    # fabric.launch()

    os.makedirs(args.cfg.save_dir, exist_ok=True)

    dataset_name: str = args.cfg.dataset.name
    if dataset_name.startswith("split_cifar"):
        dm = SplitCIFARDataModule(
            num_tasks=args.cfg.dataset.num_tasks,
            num_classes_per_task=args.cfg.dataset.num_classes_per_task,
            data_dir=args.cfg.dataset.root_dir,
            batch_size=args.cfg.learning.batch_size,
            # num_workers=args.cfg.dataset.num_workers,
        )
    elif dataset_name.startswith("split_imagenet_r"):
        dm = SplitImageNetRDataModule(
            num_tasks=args.cfg.dataset.num_tasks,
            num_classes_per_task=args.cfg.dataset.num_classes_per_task,
            data_dir=args.cfg.dataset.root_dir,
            num_workers=args.cfg.dataset.num_workers,
            batch_size=args.cfg.learning.batch_size,
            device=args.cfg.device,
        )
    else:
        raise NotImplementedError(
            f"Dataset {args.cfg.dataset.name} is not implemented. Please check the dataset name."
        )
    

    dm.prepare_data()
    [dm.setup(stage) for stage in tqdm(["fit", "test"], desc="Setting Up Datasets...")]

    mnet = get_mnet_model(args)
    hnet = get_hnet_model(args, mnet)
    task_embs = [
        torch.randn(
            args.cfg.model.task_emb_dim, requires_grad=False, device=args.cfg.device
        )
        for _ in range(args.cfg.dataset.num_tasks)
    ]

    for idx in range(len(task_embs)):
        torch.nn.init.normal_(task_embs[idx], mean=0.0, std=1.0)

    init_network_weights(hnet.parameters())

    start_task_id = 0
    if args.cfg.resume_from_task_id != -1:
        logger.info(f"Resume from task_id: {args.cfg.resume_from_task_id}")

        start_task_id = args.cfg.resume_from_task_id
        checkpoint = torch.load(
            args.cfg.resume_from_checkpoint_path, map_location=args.cfg.device
        )
        hnet.load_state_dict(checkpoint["hnet"])
        res = mnet.load_state_dict(checkpoint["mnet"], strict=False)
        print(
            f"mnet.load_state_dict:\n missing_keys: [{res.missing_keys}] \n unexpected_keys: [{res.unexpected_keys}] \n"
        )
        for idx, emb in enumerate(checkpoint["task_embs"]):
            task_embs[idx] = emb.requires_grad_(False)
        del checkpoint

        logger.info(f"checkpoint loaded: {args.cfg.resume_from_checkpoint_path}")

    logger.info(f"=====All tasks train start=====")

    for current_task_id in range(start_task_id, args.cfg.dataset.num_tasks):
        # fabric.setup_dataloaders(dm)
        # cl_reg = current_task_id > 0
        emb_reg = current_task_id > 1 and args.emb_reg

        # initialize embedding with previous emb
        if current_task_id != 0:
            task_embs[current_task_id] = task_embs[current_task_id - 1].clone()

        train(
            args=args,
            mnet=mnet,
            hnet=hnet,
            task_id=current_task_id,
            task_embs=task_embs,
            train_dataloader=dm.train_dataloader_list()[current_task_id],
            test_dataloader=dm.test_dataloader_list()[current_task_id],
            emb_reg=emb_reg
        )

        # test_on_single_task(
        #     args,
        #     mnet,
        #     hnet,
        #     current_task_id,
        #     task_embs[current_task_id],
        #     dm.test_dataloader_list()[current_task_id],
        # )

        torch.save(
            {
                "finished_task_id": current_task_id,
                "mnet": mnet.state_dict(),
                "hnet": hnet.state_dict(),
                "task_embs": task_embs,
            },
            path.join(args.cfg.save_dir, f"checkpoint_{current_task_id}.pt"),
        )

        test_acc_list = test_on_all_tasks(
            args,
            mnet,
            hnet,
            task_embs,
            dm.test_dataloader_list(),
            # max_task_id=current_task_id,
        )
        args.tb_logger.add_scalars(
            f"Test_all",
            {f"task_{i}": test_acc_list[i] for i in range(args.cfg.dataset.num_tasks)},
            current_task_id,
        )

    logger.info(f"=====All tasks train end=====")
    test_acc_list = test_on_all_tasks(
        args, mnet, hnet, task_embs, dm.test_dataloader_list()
    )
    test_acc_list = test_on_all_tasks_without_task_id(
        args, mnet, hnet, task_embs, dm.test_dataloader_list()
    )
