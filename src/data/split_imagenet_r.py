import logging
import os
from pathlib import Path

import lightning as L
import numpy as np
import torch
import yaml
from lightning.fabric.utilities.seed import (pl_worker_init_function,
                                             seed_everything)
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision.transforms import v2 as transforms_v2
from tqdm import tqdm

logger = logging.getLogger(__name__)


DATA_CONF_FILE_NAME_TRAIN = "imagenet-r_train.yaml"
DATA_CONF_FILE_NAME_TEST = "imagenet-r_test.yaml"


class Transform_ToDevice(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, img):
        return img.to(device=self.device)


def get_load_transform(device):
    # transform_to_tensor = transforms.PILToTensor() #  this does not scale values
    # transform_resize = transforms.Resize((224, 224))
    # pre_transform = transforms_v2.Compose( [
    #     transforms_v2.PILToTensor(),
    # ] )
    # post_transform = transforms_v2.Compose([
    #     # https://pytorch.org/vision/main/transforms.html#performance-considerations
    #     transforms_v2.ToDtype(torch.uint8, scale=True),
    #     # transforms_v2.RGB(), # can't deal with RGBA
    #     transforms_v2.Resize((224, 224)), # uint8 for resizing
    #     transforms_v2.ToDtype(torch.float32, scale=True),
    # ])
    _transform = transforms_v2.Compose(
        [
            transforms_v2.PILToTensor(),
            Transform_ToDevice(device),
            transforms_v2.ToDtype(torch.uint8, scale=True),
            # transforms_v2.RGB(), # can't deal with RGBA
            # uint8 for resizing
            # https://pytorch.org/vision/main/transforms.html#performance-considerations
            transforms_v2.Resize((224, 224)),
            transforms_v2.ToDtype(torch.float32, scale=True),
        ]
    )
    return _transform


def get_dataloader_transform():
    _normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    train_transform = transforms.Compose(
        [
            # transforms.ToTensor(),
            # transforms_v2.ToDtype(torch.float32, scale=True),
            transforms.RandomHorizontalFlip(),
            # transforms.RandomCrop(size=[32, 32], padding=4),
            transforms.RandomResizedCrop(224),
            _normalize,
        ]
    )
    test_transform = transforms.Compose(
        [
            # transforms_v2.ToDtype(torch.float32, scale=True),
            # transforms.Resize(224),
            _normalize,
        ]
    )
    return train_transform, test_transform


# 200 classes in total, 10 tasks, 20 classes per task
class SplitImageNetRDataModule:
    def __init__(
        self,
        num_tasks: int = 10,
        num_classes_per_task: int = 20,
        data_dir: str = "./data",
        batch_size: int = 32,
        device: str = "cpu",
        num_workers: int = 0,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.device = device
        self.num_workers = num_workers

        assert 1 <= num_tasks <= 10
        self.num_tasks = num_tasks
        self.num_classes_per_task = num_classes_per_task

        train_transform, test_transform = get_dataloader_transform()
        target_transform = lambda x: x % num_classes_per_task
        self.data_module = _ImageNetRDataModule(
            data_dir=self.data_dir,
            data_config_dir=Path(__file__).parent / "splits",
            batch_size=batch_size,
            device=device,
            train_transform=train_transform,
            test_transform=test_transform,
            target_transform=target_transform,
        )
        self.initialized_set = set()

    def prepare_data(self):
        self.data_module.prepare_data()

    def setup(self, stage: str):
        if stage in self.initialized_set:
            return
        self.initialized_set.add(stage)

        self.data_module.setup(stage)

        if stage == "fit":
            self.train_dataset_list = self._split(self.data_module.train_dataset)
        elif stage == "test":
            self.test_dataset_list = self._split(self.data_module.test_dataset)
        else:
            raise ValueError(f"stage {stage} is not supported")

    def _split(self, dataset):
        assert isinstance(
            dataset, ImageNetRDataset
        ), "dataset should be an ImageNetRDataset"

        result_list = []

        for i in range(0, self.num_tasks):
            labels = list(
                range(
                    i * self.num_classes_per_task,
                    (i + 1) * self.num_classes_per_task,
                )
            )
            # filter out labels not in the task
            indexes = [
                i for i, (label) in enumerate(dataset.targets) if label in labels
            ]
            result_list.append(Subset(dataset, indexes))

        return result_list

    def train_dataloader_list(self):
        return [
            DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=True,
                worker_init_fn=pl_worker_init_function,
                num_workers=self.num_workers,
            )
            for dataset in self.train_dataset_list
        ]

    def test_dataloader_list(self):
        return [
            DataLoader(
                dataset,
                batch_size=self.batch_size,
                worker_init_fn=pl_worker_init_function,
                num_workers=self.num_workers,
            )
            for dataset in self.test_dataset_list
        ]


class _ImageNetRDataModule(L.LightningDataModule):
    data_dir: Path
    batch_size: int
    train_dataset: TensorDataset
    test_dataset: TensorDataset

    def __init__(
        self,
        data_dir: Path,
        data_config_dir: Path,
        batch_size: int = 32,
        train_transform=None,
        test_transform=None,
        target_transform=None,
        device: str = "cpu",
    ):
        super().__init__()
        self.data_dir = data_dir
        self.data_config_dir = data_config_dir
        self.batch_size = batch_size
        self.device = device

        self.train_transform = train_transform
        self.test_transform = test_transform
        self.target_transform = target_transform

    def prepare_data(self):
        assert self.data_dir.exists(), f"{self.data_dir} does not exist"
        assert (self.data_config_dir / DATA_CONF_FILE_NAME_TRAIN).exists()
        assert (self.data_config_dir / DATA_CONF_FILE_NAME_TEST).exists()

    def setup(self, stage: str):
        if stage == "fit":
            transform = self.train_transform
            data_config_file_path = (
                self.data_config_dir / DATA_CONF_FILE_NAME_TRAIN
            )
            self.train_dataset = ImageNetRDataset(
                self.data_dir,
                data_config_file_path,
                device=self.device,
                transform=transform,
                target_transform=self.target_transform,
                cache_dir=self.data_dir / "pt_cache" / "train",
            )
        elif stage == "test":
            transform = self.test_transform
            data_config_file_path = (
                Path(self.data_config_dir) / DATA_CONF_FILE_NAME_TEST
            )
            self.test_dataset = ImageNetRDataset(
                self.data_dir,
                data_config_file_path,
                device=self.device,
                transform=transform,
                target_transform=self.target_transform,
                cache_dir=self.data_dir / "pt_cache" / "test",
            )
        else:
            raise ValueError(f"stage {stage} is not supported")

    # def train_dataloader(self):
    #     return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    # def test_dataloader(self):
    #     return DataLoader(self.test_dataset, batch_size=self.batch_size)


class ImageNetRDataset(Dataset):
    def __init__(
        self, data_dir, data_config_file_path, device, transform, target_transform, cache_dir
    ):
        super().__init__()

        self.data_dir = data_dir
        self.data_config_file_path = data_config_file_path
        self.cache_dir = cache_dir

        self.device = device
        self.transform = transform
        self.target_transform = target_transform

        cache_path = self.cache_dir / "data.pt"
        if os.path.exists(cache_path):
            logger.info(f"Loading cached dataset from {cache_path}")
            dataset = torch.load(cache_path, weights_only=True, map_location=self.device)
            self.images, self.targets = dataset["images"], dataset["targets"]
            return

        data_config = yaml.load(
            open(data_config_file_path, "r"), Loader=yaml.FullLoader
        )
        image_path_list, target_list = data_config["data"], data_config["targets"]

        targets = torch.tensor(target_list)

        images = []
        _loading_transform = get_load_transform(device=self.device)
        for image_path in tqdm(image_path_list):
            # image_path:str = image_path.replace("data/imagenet-r/", "")
            with Image.open(os.path.join(self.data_dir, image_path)) as image:
                image = image.convert("RGB") # required! some are grayscale/RGBA
                # image = pre_transform(image)
                # image = image.to(device=self.device)
                # image = post_transform(image)
                image = _loading_transform(image)
                assert image.shape == (3, 224, 224), f"image shape {image.shape} is not valid"
                images.append(image)
        images = torch.stack(images).to(device=self.device)

        self.images = images
        self.targets = targets

        # Save the dataset to cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save( {"images": self.images, "targets": self.targets}, cache_path )
        logger.info(f"Saved dataset to {cache_path}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        target = self.targets[index]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            target = self.target_transform(target)
        return image, target
