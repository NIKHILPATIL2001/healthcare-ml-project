"""
Training loop, EarlyStopping, and evaluation utilities for CNN experiments.

Design decisions:
  - AdamW (not Adam): decoupled weight decay is more principled for L2 regularisation.
  - ReduceLROnPlateau on val_loss: adapts the LR based on actual training dynamics
    rather than a fixed schedule.
  - EarlyStopping tracks val_loss; restores best weights from checkpoint to avoid
    returning a model that has started to overfit the validation set.
  - Per-epoch metrics are both logged (stdout + file) and accumulated in a history
    dict that is returned for downstream plotting and JSON serialisation.
"""

import json
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import (
    CNN_EARLY_STOPPING_PATIENCE,
    CNN_LR,
    CNN_WEIGHT_DECAY,
    REPORTS_DIR,
    CNN_SCHEDULER,
)
from src.cnn.schedulers import build_scheduler
from src.logger import get_logger

log = get_logger("cnn.training")

_TRAINING_LOG = REPORTS_DIR / "training_log.txt"


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """
    Monitor validation loss and stop training when it stops improving.

    Saves the best model weights to a temporary buffer so they can be
    restored at the end of training (avoids returning a model from a
    degraded epoch).
    """

    def __init__(self, patience: int = CNN_EARLY_STOPPING_PATIENCE, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.counter: int = 0
        self.best_weights: Optional[dict] = None
        self.stopped_epoch: int = 0

    def __call__(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """
        Returns True if training should stop.

        Args:
            val_loss:  Current epoch validation loss.
            model:     The model being trained (for checkpoint).
            epoch:     Current epoch number (for reporting).
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stopped_epoch = epoch
                return True
        return False

    def restore_best(self, model: nn.Module) -> None:
        """Load the best-checkpoint weights back into model."""
        if self.best_weights is not None:
            model.load_state_dict(
                {k: v.to(next(model.parameters()).device) for k, v in self.best_weights.items()}
            )


# ---------------------------------------------------------------------------
# Epoch-level helpers
# ---------------------------------------------------------------------------

def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
) -> tuple[float, float]:
    """
    Run one full pass over a DataLoader.

    Returns (avg_loss, accuracy).  Pass optimizer=None for eval mode.
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.float().to(device).unsqueeze(1)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).long()
            correct += (preds == labels.long()).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float = CNN_LR,
    weight_decay: float = CNN_WEIGHT_DECAY,
    scheduler_type: str = CNN_SCHEDULER,
    patience: int = CNN_EARLY_STOPPING_PATIENCE,
    device: Optional[torch.device] = None,
    run_tag: str = "",
) -> dict:
    """
    Train a binary-classification CNN with AdamW + LR scheduler + early stopping.

    Args:
        model:          The CNN to train (modified in-place; best weights restored).
        train_loader:   DataLoader for the training split.
        val_loader:     DataLoader for the validation split.
        epochs:         Maximum number of training epochs.
        lr:             Initial learning rate for AdamW.
        weight_decay:   L2 penalty coefficient (AdamW decoupled weight decay).
        scheduler_type: "plateau" (ReduceLROnPlateau) or "step" (StepLR).
        patience:       EarlyStopping patience in epochs.
        device:         torch.device; defaults to CUDA if available else CPU.
        run_tag:        Label for log lines (e.g. "BaselineCNN").

    Returns:
        History dict: {"train_loss": [...], "val_loss": [...],
                       "train_acc": [...], "val_acc": [...],
                       "lr": [...], "stopped_epoch": int}
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler, needs_val_loss = build_scheduler(optimizer, scheduler_type)
    stopper = EarlyStopping(patience=patience)

    history: dict = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "lr": [], "stopped_epoch": 0,
    }

    tag = f"[{run_tag}] " if run_tag else ""
    log.info("%sStarting training: epochs=%d  lr=%.4f  wd=%.5f  scheduler=%s  patience=%d",
             tag, epochs, lr, weight_decay, scheduler_type, patience)

    with _TRAINING_LOG.open("a") as flog:
        flog.write(f"\n=== {run_tag} training run ===\n")

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, optimizer, device)
            vl_loss, vl_acc = _run_epoch(model, val_loader, criterion, None, device)

            current_lr = optimizer.param_groups[0]["lr"]
            gap = vl_loss - tr_loss

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(vl_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(vl_acc)
            history["lr"].append(current_lr)

            line = (
                f"epoch={epoch:03d}  train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
                f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}  gap={gap:+.4f}  "
                f"lr={current_lr:.2e}  elapsed={time.time()-t0:.1f}s"
            )
            log.info("%s%s", tag, line)
            flog.write(line + "\n")

            if needs_val_loss:
                scheduler.step(vl_loss)
            else:
                scheduler.step()

            if stopper(vl_loss, model, epoch):
                log.info("%sEarly stopping triggered at epoch %d (patience=%d). "
                         "Best val_loss=%.4f", tag, epoch, patience, stopper.best_loss)
                history["stopped_epoch"] = epoch
                break

        stopper.restore_best(model)
        if not history["stopped_epoch"]:
            history["stopped_epoch"] = epochs

    return history


def save_history(history: dict, path: Path) -> None:
    """Persist training history dict to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2))
    log.info("Training history saved → %s", path)
