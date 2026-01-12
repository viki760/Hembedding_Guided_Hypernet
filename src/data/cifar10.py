import lightning as L
import torch
from torch.utils.data import DataLoader, random_split

# Note - you must have torchvision installed for this example
from torchvision.datasets import CIFAR10


class CIFAR10DataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir: str = "./data",
        batch_size: int = 32,
        transform=None,
        target_transform=None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.transform = transform
        self.target_transform = target_transform

    def prepare_data(self):
        # download
        CIFAR10(self.data_dir, train=True, download=True)
        CIFAR10(self.data_dir, train=False, download=True)

    def setup(self, stage: str):
        if stage == "fit":
            # cifar10 = CIFAR10(self.data_dir, train=True, transform=self.transform)
            # self.cifar10_train, self.cifar10_val = random_split(
            #     cifar10, [0.9, 0.1], generator=torch.Generator().manual_seed(42)
            # )
            self.train_dataset = CIFAR10(
                self.data_dir,
                train=True,
                transform=self.transform,
                target_transform=self.target_transform,
            )

        if stage == "test":
            self.test_dataset = CIFAR10(
                self.data_dir,
                train=False,
                transform=self.transform,
                target_transform=self.target_transform,
            )

        # if stage == "predict":
        #     self.cifar10_predict = CIFAR10(self.data_dir, train=False, transform=self.transform)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    # def val_dataloader(self):
    #     return DataLoader(self.cifar10_val, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size)

    # def predict_dataloader(self):
    #     return DataLoader(self.cifar10_predict, batch_size=32)
