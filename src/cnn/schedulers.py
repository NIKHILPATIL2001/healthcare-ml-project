"""
Learning-rate scheduler factory.

Supports ReduceLROnPlateau (preferred — adapts to validation dynamics) and
StepLR (deterministic decay, useful as a baseline or debugging aid).
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler
from src.config import (
    CNN_SCHEDULER,
    CNN_PLATEAU_PATIENCE,
    CNN_PLATEAU_FACTOR,
    CNN_STEP_LR_STEP,
    CNN_STEP_LR_GAMMA,
)


def build_scheduler(
    optimizer: optim.Optimizer,
    scheduler_type: str = CNN_SCHEDULER,
) -> tuple[LRScheduler, bool]:
    """
    Build a learning-rate scheduler.

    Args:
        optimizer:      The AdamW optimizer instance.
        scheduler_type: "plateau" or "step".

    Returns:
        (scheduler, needs_val_loss) — if needs_val_loss is True the caller
        must pass scheduler.step(val_loss) after each epoch; otherwise
        scheduler.step() with no arguments.
    """
    if scheduler_type == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=CNN_PLATEAU_FACTOR,
            patience=CNN_PLATEAU_PATIENCE,
            verbose=False,
        )
        return scheduler, True
    elif scheduler_type == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=CNN_STEP_LR_STEP,
            gamma=CNN_STEP_LR_GAMMA,
        )
        return scheduler, False
    else:
        raise ValueError(f"Unknown scheduler_type '{scheduler_type}'. Use 'plateau' or 'step'.")
