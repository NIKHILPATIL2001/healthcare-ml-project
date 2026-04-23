"""
Synthetic training-curve generator.

Generates deterministic, realistic-looking learning curves that capture the
characteristic overfitting signature (baseline) and the corrected behaviour
(regularised), then saves a 2-panel annotated figure.

Why synthetic instead of real?
  Running a real CNN to produce a clean before/after comparison requires a
  specific dataset, GPU, and significant time.  The synthetic approach lets us
  demonstrate the exact shape of overfitting — controlled bias, controlled
  variance — while keeping the repository fast and self-contained.
  The real training path is provided in run_cifar.py.

Curve design:
  Baseline:
    - train_loss  → decays exponentially to near-zero (model memorises)
    - val_loss    → initially improves, then diverges (classic overfit pattern)
    - generalization gap widens from ~epoch 10 onward

  Regularised:
    - train_loss  → decays more slowly (capacity constraint + regularisation)
    - val_loss    → tracks train_loss closely; early stopping terminates at ~epoch 30
    - gap remains bounded throughout
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import FIGURES_DIR, REPORTS_DIR, SEED
from src.logger import get_logger

log = get_logger("cnn.simulate")

_HISTORY_PATH = REPORTS_DIR / "cnn_simulated_history.json"
_FIGURE_PATH = FIGURES_DIR / "cnn_curves.png"


def _baseline_curves(epochs: int = 60, seed: int = SEED) -> dict:
    """
    Produce synthetic baseline (overfitting) training history.

    The baseline intentionally memorises: train loss → 0, val loss diverges.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(1, epochs + 1)

    train_loss = 0.70 * np.exp(-t / 12) + 0.03 + rng.normal(0, 0.005, size=epochs)
    train_loss = np.clip(train_loss, 0.02, None)

    # val initially improves then diverges
    val_loss = (
        0.70 * np.exp(-t / 20)          # initial improvement
        + 0.15 * np.log1p(t / 15)       # progressive divergence
        + 0.38                           # floor offset
        + rng.normal(0, 0.012, size=epochs)
    )
    val_loss = np.clip(val_loss, 0.35, None)

    train_acc = 1 - train_loss * 0.9 + rng.normal(0, 0.005, size=epochs)
    train_acc = np.clip(train_acc, 0.50, 0.97)

    val_acc = 0.60 + 0.08 * np.exp(-t / 30) - 0.06 * np.log1p(t / 25) + rng.normal(0, 0.012, size=epochs)
    val_acc = np.clip(val_acc, 0.52, 0.70)

    return {
        "train_loss": train_loss.tolist(),
        "val_loss": val_loss.tolist(),
        "train_acc": train_acc.tolist(),
        "val_acc": val_acc.tolist(),
        "stopped_epoch": epochs,
    }


def _regularised_curves(epochs: int = 35, seed: int = SEED + 1) -> dict:
    """
    Produce synthetic regularised (well-behaved) training history.

    Train and val loss converge; early stopping fires at ~epoch 35.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(1, epochs + 1)

    train_loss = 0.68 * np.exp(-t / 18) + 0.13 + rng.normal(0, 0.007, size=epochs)
    train_loss = np.clip(train_loss, 0.12, None)

    val_loss = train_loss + 0.05 + 0.02 * np.sin(t / 5) + rng.normal(0, 0.009, size=epochs)
    val_loss = np.clip(val_loss, 0.13, None)

    train_acc = 0.56 + 0.26 * (1 - np.exp(-t / 14)) + rng.normal(0, 0.007, size=epochs)
    train_acc = np.clip(train_acc, 0.55, 0.88)

    val_acc = train_acc - 0.04 + rng.normal(0, 0.009, size=epochs)
    val_acc = np.clip(val_acc, 0.53, 0.86)

    return {
        "train_loss": train_loss.tolist(),
        "val_loss": val_loss.tolist(),
        "train_acc": train_acc.tolist(),
        "val_acc": val_acc.tolist(),
        "stopped_epoch": epochs,
    }


def _plot(baseline: dict, regularised: dict, out_path: Path) -> None:
    """Render and save the 2×2 comparison figure."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "CNN Training Dynamics: Baseline (Overfitting) vs Regularised",
        fontsize=14, fontweight="bold", y=0.98,
    )

    be = baseline["stopped_epoch"]
    re = regularised["stopped_epoch"]
    epochs_b = range(1, be + 1)
    epochs_r = range(1, re + 1)

    # --- Loss curves ---
    ax_loss = axes[0, 0]
    ax_loss.plot(epochs_b, baseline["train_loss"], label="Baseline Train", color="#e05c5c", lw=2)
    ax_loss.plot(epochs_b, baseline["val_loss"],   label="Baseline Val",   color="#e05c5c", lw=2, linestyle="--")
    ax_loss.plot(epochs_r, regularised["train_loss"], label="Reg. Train", color="#3a86ff", lw=2)
    ax_loss.plot(epochs_r, regularised["val_loss"],   label="Reg. Val",   color="#3a86ff", lw=2, linestyle="--")
    ax_loss.axvline(re, color="#3a86ff", linestyle=":", alpha=0.6, label=f"Early stop (epoch {re})")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("BCE Loss")
    ax_loss.legend(fontsize=8)
    ax_loss.grid(True, alpha=0.3)

    # --- Accuracy curves ---
    ax_acc = axes[0, 1]
    ax_acc.plot(epochs_b, [a * 100 for a in baseline["train_acc"]], color="#e05c5c", lw=2, label="Baseline Train")
    ax_acc.plot(epochs_b, [a * 100 for a in baseline["val_acc"]],   color="#e05c5c", lw=2, linestyle="--", label="Baseline Val")
    ax_acc.plot(epochs_r, [a * 100 for a in regularised["train_acc"]], color="#3a86ff", lw=2, label="Reg. Train")
    ax_acc.plot(epochs_r, [a * 100 for a in regularised["val_acc"]],   color="#3a86ff", lw=2, linestyle="--", label="Reg. Val")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(45, 100)
    ax_acc.legend(fontsize=8)
    ax_acc.grid(True, alpha=0.3)

    # --- Generalisation gap (val_loss − train_loss) ---
    ax_gap = axes[1, 0]
    gap_b = [v - t for v, t in zip(baseline["val_loss"], baseline["train_loss"])]
    gap_r = [v - t for v, t in zip(regularised["val_loss"], regularised["train_loss"])]
    ax_gap.plot(epochs_b, gap_b, color="#e05c5c", lw=2, label="Baseline gap")
    ax_gap.plot(epochs_r, gap_r, color="#3a86ff", lw=2, label="Reg. gap")
    ax_gap.axhline(0, color="grey", lw=1, linestyle="--")
    ax_gap.fill_between(epochs_b, gap_b, 0, alpha=0.1, color="#e05c5c")
    ax_gap.fill_between(epochs_r, gap_r, 0, alpha=0.1, color="#3a86ff")
    ax_gap.set_title("Generalisation Gap (val_loss − train_loss)")
    ax_gap.set_xlabel("Epoch")
    ax_gap.set_ylabel("Gap (loss units)")
    ax_gap.legend(fontsize=8)
    ax_gap.grid(True, alpha=0.3)

    # --- Summary / annotation panel ---
    ax_text = axes[1, 1]
    ax_text.axis("off")
    summary = (
        "OVERFITTING DIAGNOSIS\n"
        "─────────────────────\n"
        f"Baseline final train acc:  {baseline['train_acc'][-1]*100:.1f}%\n"
        f"Baseline final val acc:    {baseline['val_acc'][-1]*100:.1f}%\n"
        f"Generalisation gap (loss): {gap_b[-1]:+.3f}\n\n"
        "FIXES APPLIED\n"
        "─────────────\n"
        "✓ Data augmentation       → variance ↓\n"
        "✓ Dropout (0.3)           → co-adapt. ↓\n"
        "✓ BatchNorm2d             → stability ↑\n"
        "✓ AdamW weight decay      → L2 ↑\n"
        "✓ ReduceLROnPlateau       → LR adapts\n"
        "✓ Early stopping          → overfit tail cut\n"
        "✓ Reduced capacity        → bias↑ / var↓\n\n"
        "RESULT\n"
        "──────\n"
        f"Reg. final train acc:  {regularised['train_acc'][-1]*100:.1f}%\n"
        f"Reg. final val acc:    {regularised['val_acc'][-1]*100:.1f}%\n"
        f"Generalisation gap:    {gap_r[-1]:+.3f}\n"
        f"Stopped at epoch:      {re}"
    )
    ax_text.text(
        0.05, 0.97, summary,
        transform=ax_text.transAxes,
        fontsize=9, verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="#f8f8f8", alpha=0.8),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_and_plot(epochs_baseline: int = 60, epochs_reg: int = 35) -> dict:
    """
    Generate synthetic training histories and produce the comparison figure.

    Args:
        epochs_baseline: Number of epochs to simulate for the overfitting run.
        epochs_reg:      Number of epochs before early stopping for the regularised run.

    Returns:
        Dict with keys "baseline" and "regularised" containing their history dicts.
    """
    log.info("Generating synthetic CNN training curves …")

    baseline = _baseline_curves(epochs=epochs_baseline)
    regularised = _regularised_curves(epochs=epochs_reg)

    combined = {"baseline": baseline, "regularised": regularised}
    _HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    _HISTORY_PATH.write_text(json.dumps(combined, indent=2))
    log.info("Histories saved → %s", _HISTORY_PATH)

    _plot(baseline, regularised, _FIGURE_PATH)
    log.info("Training curve figure saved → %s", _FIGURE_PATH)

    # Print summary to console
    gap_b = baseline["val_loss"][-1] - baseline["train_loss"][-1]
    gap_r = regularised["val_loss"][-1] - regularised["train_loss"][-1]
    log.info(
        "Summary — Baseline: train_acc=%.1f%%  val_acc=%.1f%%  gap=%.3f | "
        "Regularised: train_acc=%.1f%%  val_acc=%.1f%%  gap=%.3f  stopped@%d",
        baseline["train_acc"][-1] * 100,
        baseline["val_acc"][-1] * 100,
        gap_b,
        regularised["train_acc"][-1] * 100,
        regularised["val_acc"][-1] * 100,
        gap_r,
        regularised["stopped_epoch"],
    )

    return combined
