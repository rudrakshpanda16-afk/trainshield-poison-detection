import random
import torch
from torch.utils.data import Dataset


class BadNetsDataset(Dataset):
    """
    Injects a backdoor trigger into a fraction of samples
    and forces them to a target label.
    """

    def __init__(
        self,
        base_dataset,
        poison_fraction=0.1,
        target_label=0,
        trigger_size=3,
        trigger_value=1.0,
        seed=42
    ):
        self.base_dataset = base_dataset
        self.poison_fraction = poison_fraction
        self.target_label = target_label
        self.trigger_size = trigger_size
        self.trigger_value = trigger_value

        random.seed(seed)

        total_samples = len(base_dataset)
        num_poison = int(total_samples * poison_fraction)

        self.poisoned_ids = set(random.sample(range(total_samples), num_poison))

    def __len__(self):
        return len(self.base_dataset)

    def add_trigger(self, image):
        _, h, w = image.shape

        image = image.clone()
        image[:, h - self.trigger_size:h, w - self.trigger_size:w] = self.trigger_value

        return image

    def __getitem__(self, idx):
        image, label, sample_id = self.base_dataset[idx]

        if sample_id in self.poisoned_ids:
            image = self.add_trigger(image)
            label = self.target_label

        return image, label, sample_id

    def get_poisoned_ids(self):
        return self.poisoned_ids
