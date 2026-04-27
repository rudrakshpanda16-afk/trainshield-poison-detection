from train import train
from attacks.label_flip import LabelFlippedDataset
from data.loaders import get_dataset
from torch.utils.data import DataLoader
from detection.loss_monitor import LossMonitor

# Load dataset
dataset, meta = get_dataset("mnist", train=True)

# Inject label flipping
poisoned_dataset = LabelFlippedDataset(
    dataset,
    flip_fraction=0.1,
    num_classes=meta["num_classes"]
)

loader = DataLoader(poisoned_dataset, batch_size=64, shuffle=True)

# Train on poisoned data
model, loss_history = train("mnist")  # we’ll slightly adapt train() next if needed

# Run loss monitor
monitor = LossMonitor()
sample_ids, loss_scores = monitor.fit(loss_history)

import matplotlib.pyplot as plt
import random

poisoned_ids = poisoned_dataset.get_poisoned_ids()
all_ids = set(loss_history.keys())

# Pick one clean & one poisoned sample
clean_id = random.choice(list(all_ids - poisoned_ids))
poison_id = random.choice(list(poisoned_ids))

plt.figure()
plt.plot(loss_history[clean_id], label="Clean Sample", linewidth=2)
plt.plot(loss_history[poison_id], label="Poisoned Sample", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Dynamics: Clean vs Poisoned Sample")
plt.legend()
plt.show()