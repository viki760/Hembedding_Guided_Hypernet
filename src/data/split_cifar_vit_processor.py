import logging

import lightning as L
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR100, CIFAR10
from transformers import ViTImageProcessor, ViTImageProcessorFast, ViTForImageClassification

logger = logging.getLogger(__name__)


class SplitCIFARDataModule:
    def __init__(
        self,
        num_tasks: int,
        num_classes_per_task=10,
        data_dir: str = "./data",
        batch_size: int = 32,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size

        assert 1 <= num_tasks and num_tasks <= 11
        self.num_tasks = num_tasks
        self.num_classes_per_task = num_classes_per_task

        # _normalize = transforms.Normalize(
        #     mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        # )
        # train_transform = transforms.Compose(
        #     [
        #         transforms.ToTensor(),
        #         transforms.RandomHorizontalFlip(),
        #         # transforms.RandomCrop(size=[32, 32], padding=4),
        #         transforms.RandomResizedCrop(224),
        #         _normalize,
        #     ]
        # )
        # test_transform = transforms.Compose(
        #     [
        #         transforms.ToTensor(),
        #         transforms.Resize(224),
        #         _normalize,
        #     ]
        # )
        vit_image_processor:ViTImageProcessorFast = ViTImageProcessorFast.from_pretrained("google/vit-base-patch16-224")

        train_transform_ = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.RandomHorizontalFlip(),
                # transforms.RandomCrop(size=[32, 32], padding=4),
                transforms.RandomResizedCrop(224),
                # _normalize,
            ]
        )
        train_transform = lambda images: vit_image_processor(
            images=train_transform_(images), 
            return_tensors="pt",
            do_resize=False,
            do_rescale=False,
        )

        test_transform = lambda images: vit_image_processor(
            images=images, 
            return_tensors="pt"
        )

        target_transform_for_cifar100 = lambda x: x % num_classes_per_task

        self.cifar10 = _CIFARDataModule(
            CIFAR10,
            data_dir=data_dir,
            batch_size=batch_size,
            train_transform=train_transform,
            test_transform=test_transform,
        )
        self.cifar100 = _CIFARDataModule(
            CIFAR100,
            data_dir=data_dir,
            batch_size=batch_size,
            train_transform=train_transform,
            test_transform=test_transform,
            target_transform=target_transform_for_cifar100,  # make label to be [0, num_classes_per_task)
        )

        self.initialized_set = set()

    def prepare_data(self):
        self.cifar10.prepare_data()
        self.cifar100.prepare_data()

    def setup(self, stage: str):
        if stage in self.initialized_set:
            return
        self.initialized_set.add(stage)

        self.cifar10.setup(stage)
        self.cifar100.setup(stage)

        if stage == "fit":
            self.train_dataset_list = self._split_cifar(
                self.cifar10.train_dataset, self.cifar100.train_dataset
            )
        elif stage == "test":
            self.test_dataset_list = self._split_cifar(
                self.cifar10.test_dataset, self.cifar100.test_dataset
            )
        else:
            raise ValueError(f"stage {stage} is not supported")

    def _split_cifar(self, cifar10_dataset, cifar100_dataset):

        if self.num_tasks < 11:
            logger.info("num_tasks < 11, only cifar100 will be used")
            cifar100_task_num = self.num_tasks
            result_list = []
        else:  # 11 tasks, 1 tasks for cifar10 + 10 task for cifar100
            cifar100_task_num = self.num_tasks - 1
            result_list = [cifar10_dataset]

        for i in range(0, cifar100_task_num):
            labels = list(
                range(
                    i * self.num_classes_per_task,
                    (i + 1) * self.num_classes_per_task,
                )
            )
            # filter out labels not in the task
            indexes = [
                i
                for i, (label) in enumerate(cifar100_dataset.targets)
                if label in labels
            ]
            result_list.append(Subset(cifar100_dataset, indexes))

        return result_list

    def train_dataloader_list(self):
        return [
            DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            for dataset in self.train_dataset_list
        ]

    def test_dataloader_list(self):
        return [
            DataLoader(dataset, batch_size=self.batch_size)
            for dataset in self.test_dataset_list
        ]


class _CIFARDataModule(L.LightningDataModule):
    data_cls: CIFAR100 | CIFAR10
    data_dir: str
    batch_size: int
    transform: transforms.Compose
    train_dataset: CIFAR100
    test_dataset: CIFAR100

    def __init__(
        self,
        data_cls: CIFAR100 | CIFAR10,
        data_dir: str = "./data",
        batch_size: int = 32,
        train_transform=None,
        test_transform=None,
        target_transform=None,
    ):
        super().__init__()
        self.data_cls = data_cls
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.train_transform = train_transform
        self.test_transform = test_transform
        self.target_transform = target_transform

    def prepare_data(self):
        # download
        self.data_cls(self.data_dir, train=True, download=True)
        self.data_cls(self.data_dir, train=False, download=True)

    def setup(self, stage: str):
        if stage == "fit":
            self.train_dataset = self.data_cls(
                self.data_dir,
                train=True,
                transform=self.train_transform,
                target_transform=self.target_transform,
            )
        elif stage == "test":
            self.test_dataset = self.data_cls(
                self.data_dir,
                train=False,
                transform=self.test_transform,
                target_transform=self.target_transform,
            )
        else:
            raise ValueError(f"stage {stage} is not supported")

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size)
