import lightning as L
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms

# Note - you must have torchvision installed for this example
from torchvision.datasets import CIFAR100


class CIFAR100DataModule(L.LightningDataModule):
    data_dir: str
    batch_size: int
    transform: transforms.Compose
    train_dataset: CIFAR100
    test_dataset: CIFAR100

    def __init__(
        self,
        data_dir: str = "./data",
        batch_size: int = 32,
        train_transform=None,
        test_transform=None,
        target_transform=None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.train_transform = train_transform
        self.test_transform = test_transform
        self.target_transform = target_transform

    def prepare_data(self):
        # download
        CIFAR100(self.data_dir, train=True, download=True)
        CIFAR100(self.data_dir, train=False, download=True)

    def setup(self, stage: str):
        if stage == "fit":
            self.train_dataset = CIFAR100(
                self.data_dir,
                train=True,
                transform=self.train_transform,
                target_transform=self.target_transform,
            )
        if stage == "test":
            self.test_dataset = CIFAR100(
                self.data_dir,
                train=False,
                transform=self.test_transform,
                target_transform=self.target_transform,
            )

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size)
