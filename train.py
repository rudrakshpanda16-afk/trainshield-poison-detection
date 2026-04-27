import torch
import torch.nn as nn
import torch.optim as optim

from data.loaders import get_dataloader
from model.cnn import CNN_MNIST, CNN_CIFAR
from config import CONFIG


def train(loader, num_classes):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Choose model based on channel count
    sample_batch = next(iter(loader))
    images, _, _ = sample_batch

    if images.shape[1] == 1:
        model = CNN_MNIST(num_classes)
    else:
        model = CNN_CIFAR(num_classes)

    model.to(device)

    criterion = nn.CrossEntropyLoss(reduction="none")
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])

    loss_history = {}

    for epoch in range(CONFIG["epochs"]):

        model.train()
        epoch_loss = 0.0

        for images, labels, sample_ids in loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            losses = criterion(outputs, labels)

            losses.mean().backward()
            optimizer.step()

            for i, sid in enumerate(sample_ids):
                sid = sid.item()

                if sid not in loss_history:
                    loss_history[sid] = []

                loss_history[sid].append(losses[i].item())

            epoch_loss += losses.mean().item()

        print(f"Epoch {epoch+1} | Avg Loss: {epoch_loss:.4f}")

    return model, loss_history


if __name__ == "__main__":
    train("mnist")
