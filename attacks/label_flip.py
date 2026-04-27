import random
from torch.utils.data import Dataset


class LabelFlippedDataset(Dataset):
    """
    Wraps a dataset and flips labels for a percentage of samples.
    """

    def __init__(self, base_dataset, flip_fraction=0.15, num_classes=10, seed=42):
        self.base_dataset = base_dataset
        self.flip_fraction = flip_fraction
        self.num_classes = num_classes

        random.seed(seed)

        total_samples = len(base_dataset)
        num_flips = int(total_samples * flip_fraction)

        self.poisoned_ids = set(random.sample(range(total_samples), num_flips))

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label, sample_id = self.base_dataset[idx]

        if sample_id in self.poisoned_ids:
            new_label = random.randint(0, self.num_classes - 1)
            while new_label == label:
                new_label = random.randint(0, self.num_classes - 1)
            label = new_label

        return image, label, sample_id

    def get_poisoned_ids(self):
        return self.poisoned_ids
