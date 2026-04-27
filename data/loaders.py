import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.datasets import CIFAR10




from torchvision.datasets import MNIST, CIFAR10
from torchvision import transforms


class IndexedDataset:
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        return image, label, idx


def get_dataset(name, train=True):

    transform = transforms.ToTensor()

    if name.lower() == "mnist":

        dataset = MNIST(
            root="data_storage",
            train=train,
            download=True,
            transform=transform
        )

        dataset = IndexedDataset(dataset)

        meta = {
            "dataset_name": "mnist",
            "num_classes": 10,
            "input_shape": (1, 28, 28)
        }

        return dataset, meta

    elif name.lower() == "cifar10":

        dataset = CIFAR10(
            root="data_storage",
            train=train,
            download=True,
            transform=transform
        )

        dataset = IndexedDataset(dataset)

        meta = {
            "dataset_name": "cifar10",
            "num_classes": 10,
            "input_shape": (3, 32, 32)
        }

        return dataset, meta

    else:
        raise ValueError(f"Dataset '{name}' not supported")


def get_dataloader(dataset_name, batch_size=64, shuffle=True, train=True):
    """
    Returns a PyTorch DataLoader and dataset metadata.
    """

    dataset, metadata = get_dataset(dataset_name, train=train)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return dataloader, metadata
