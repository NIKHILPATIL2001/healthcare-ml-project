"""
Real CNN training on CIFAR-10 cat (class 3) vs dog (class 5) subset.

This script uses the same model and training code as the rest of Section 1
to demonstrate end-to-end reproducibility.  It downloads CIFAR-10 on first
run (~170 MB) and trains both BaselineCNN and RegularizedCNN for comparison.

Usage:
    python main.py section1 --mode cifar
"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from src.config import (
    CNN_BATCH_SIZE,
    CNN_EPOCHS,
    CNN_LR,
    CNN_WEIGHT_DECAY,
    CNN_SCHEDULER,
    CNN_EARLY_STOPPING_PATIENCE,
    DATA_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    SEED,
)
from src.config import set_seed
from src.cnn.augmentation import build_train_transforms, build_val_transforms
from src.cnn.models import BaselineCNN, RegularizedCNN, count_parameters
from src.cnn.training import train, save_history
from src.logger import get_logger

log = get_logger("cnn.run_cifar")

_CIFAR_DIR = DATA_DIR / "cifar10"
_CAT_CLASS = 3
_DOG_CLASS = 5
_IMAGE_SIZE = 32  # CIFAR-10 native resolution


def _get_loaders() -> tuple[DataLoader, DataLoader]:
    """Download CIFAR-10, filter to cat/dog, return train/val DataLoaders."""
    train_ds = CIFAR10(root=_CIFAR_DIR, train=True, download=True,
                       transform=build_train_transforms(_IMAGE_SIZE))
    val_ds = CIFAR10(root=_CIFAR_DIR, train=False, download=True,
                     transform=build_val_transforms(_IMAGE_SIZE))

    def _catdog_indices(ds):
        return [i for i, (_, lbl) in enumerate(ds) if lbl in (_CAT_CLASS, _DOG_CLASS)]

    train_idx = _catdog_indices(train_ds)
    val_idx = _catdog_indices(val_ds)

    # Remap labels: cat→0, dog→1
    class _BinaryWrapper(torch.utils.data.Dataset):
        def __init__(self, base_ds, indices):
            self.base = base_ds
            self.idx = indices

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            img, lbl = self.base[self.idx[i]]
            binary_lbl = 0 if lbl == _CAT_CLASS else 1
            return img, binary_lbl

    # num_workers=0 keeps data loading in the main process — necessary on macOS
    # (spawn start method) and Windows where forked worker processes frequently
    # hit permission errors or hang inside sandboxed environments.
    train_loader = DataLoader(
        _BinaryWrapper(train_ds, train_idx),
        batch_size=CNN_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False,
    )
    val_loader = DataLoader(
        _BinaryWrapper(val_ds, val_idx),
        batch_size=CNN_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False,
    )

    log.info("CIFAR-10 cat/dog: %d train samples, %d val samples",
             len(train_idx), len(val_idx))
    return train_loader, val_loader


def _plot_comparison(baseline_h: dict, reg_h: dict) -> None:
    """Save a comparison figure to artifacts/figures/cnn_cifar_curves.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("CIFAR-10 Cat vs Dog — Real Training Results", fontsize=13, fontweight="bold")

    be = baseline_h["stopped_epoch"]
    re = reg_h["stopped_epoch"]

    ax1.plot(range(1, be + 1), baseline_h["val_loss"], label="Baseline val", color="#e05c5c", lw=2)
    ax1.plot(range(1, be + 1), baseline_h["train_loss"], label="Baseline train", color="#e05c5c", lw=2, linestyle="--")
    ax1.plot(range(1, re + 1), reg_h["val_loss"], label="Reg. val", color="#3a86ff", lw=2)
    ax1.plot(range(1, re + 1), reg_h["train_loss"], label="Reg. train", color="#3a86ff", lw=2, linestyle="--")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(range(1, be + 1), [a * 100 for a in baseline_h["val_acc"]], color="#e05c5c", lw=2, label="Baseline val")
    ax2.plot(range(1, re + 1), [a * 100 for a in reg_h["val_acc"]], color="#3a86ff", lw=2, label="Reg. val")
    ax2.set_title("Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out = FIGURES_DIR / "cnn_cifar_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("CIFAR comparison figure → %s", out)


def run() -> None:
    """Train BaselineCNN and RegularizedCNN on CIFAR-10 cat/dog and save results."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    train_loader, val_loader = _get_loaders()

    results = {}
    for model_cls in [BaselineCNN, RegularizedCNN]:
        model = model_cls(num_classes=1, image_size=_IMAGE_SIZE)
        log.info("%s — %d trainable parameters", model.name, count_parameters(model))

        history = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=CNN_EPOCHS,
            lr=CNN_LR,
            weight_decay=CNN_WEIGHT_DECAY,
            scheduler_type=CNN_SCHEDULER,
            patience=CNN_EARLY_STOPPING_PATIENCE,
            device=device,
            run_tag=model.name,
        )
        save_history(history, REPORTS_DIR / f"cnn_cifar_{model.name.lower()}_history.json")
        results[model.name] = history

    _plot_comparison(results["BaselineCNN"], results["RegularizedCNN"])

    log.info(
        "CIFAR run complete — Baseline val_acc=%.1f%%  Regularised val_acc=%.1f%%",
        results["BaselineCNN"]["val_acc"][-1] * 100,
        results["RegularizedCNN"]["val_acc"][-1] * 100,
    )
