"""Train TinyTransformer on Fashion-MNIST with the exact Softmax.

Keeps the weights with the best validation accuracy. The test set is not used here.

Run: python Neural_Network/train.py [--epochs N]
"""
import argparse
import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from model import TinyTransformer

SEED = 0
VAL_SIZE = 5000
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
MEAN, STD = 0.2860, 0.3530       # Fashion-MNIST training set statistics

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT = ROOT / "checkpoints" / "tiny_transformer.pt"
RESULTS_DIR = ROOT.parent / "Results" / "fashion_mnist"


def load_tensors(train):
    ds = datasets.FashionMNIST(DATA_DIR, train=train, download=True)
    images = (ds.data.float().unsqueeze(1) / 255.0 - MEAN) / STD
    return images, ds.targets


@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    correct = sum((model(x).argmax(1) == y).sum().item() for x, y in loader)
    return correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    images, labels = load_tensors(train=True)
    order = torch.randperm(len(images))
    val_idx, train_idx = order[:VAL_SIZE], order[VAL_SIZE:]
    train_loader = DataLoader(TensorDataset(images[train_idx], labels[train_idx]),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(images[val_idx], labels[val_idx]), batch_size=512)

    model = TinyTransformer()
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log, best_val = [], 0.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
        scheduler.step()

        val_acc = accuracy(model, val_loader)
        train_loss = total_loss / len(train_loader.dataset)
        log.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), CHECKPOINT)
        print(f"epoch {epoch:>2}  loss {train_loss:.4f}  val {100 * val_acc:.2f}%  {time.time() - start:.0f}s",
              flush=True)

    with open(RESULTS_DIR / "training_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        writer.writeheader()
        writer.writerows(log)
    print(f"Best validation accuracy {100 * best_val:.2f}%. Saved {CHECKPOINT}")


if __name__ == "__main__":
    main()
