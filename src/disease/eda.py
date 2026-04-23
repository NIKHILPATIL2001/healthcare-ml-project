"""
Exploratory Data Analysis for the UCI Heart Disease dataset.

Produces the following saved artefacts (all PNG, logged):
  - eda_class_balance.png       — target distribution bar chart
  - eda_numeric_distributions.png — KDE + rug plots per numeric feature by target
  - eda_correlation_heatmap.png — Pearson correlation matrix of numeric features
  - eda_missingness.png         — missing-value heatmap (if any missingness exists)

All figures are saved to artifacts/figures/.
Key statistics are logged at INFO level.
"""

import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURES_DIR
from src.disease.data import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.logger import get_logger

log = get_logger("disease.eda")

_PALETTE = {0: "#3a86ff", 1: "#e05c5c"}
_TARGET_LABELS = {0: "No Disease", 1: "Disease"}


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURES_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("EDA figure saved → %s", path)


def _class_balance(X: pd.DataFrame, y: pd.Series) -> None:
    """Bar chart showing class distribution and percentage."""
    counts = y.value_counts().sort_index()
    labels = [_TARGET_LABELS[k] for k in counts.index]
    colors = [_PALETTE[k] for k in counts.index]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{count} ({count/len(y)*100:.1f}%)", ha="center", va="bottom", fontsize=10)
    ax.set_title("Target Class Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(counts.values) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "eda_class_balance.png")
    log.info("Class balance: %s", counts.to_dict())


def _numeric_distributions(X: pd.DataFrame, y: pd.Series) -> None:
    """KDE plots for each numeric feature, split by target class."""
    available = [f for f in NUMERIC_FEATURES if f in X.columns]
    n = len(available)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 4))
    axes = axes.flatten()

    df = X.copy()
    df["target"] = y.values

    for i, feat in enumerate(available):
        ax = axes[i]
        for label, color in _PALETTE.items():
            subset = df[df["target"] == label][feat].dropna()
            subset.plot.kde(ax=ax, label=_TARGET_LABELS[label], color=color, lw=2)
            ax.axvline(subset.median(), color=color, linestyle="--", alpha=0.6, lw=1)
        ax.set_title(feat)
        ax.set_xlabel(feat)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Numeric Feature Distributions by Target", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "eda_numeric_distributions.png")

    # Log per-feature group statistics
    for feat in available:
        grouped = df.groupby("target")[feat].agg(["mean", "median", "std"])
        log.info("%s stats by class:\n%s", feat, grouped.to_string())


def _correlation_heatmap(X: pd.DataFrame) -> None:
    """Pearson correlation heatmap for numeric features."""
    available = [f for f in NUMERIC_FEATURES if f in X.columns]
    corr = X[available].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        annot=True, fmt=".2f",
        cmap="coolwarm", center=0,
        linewidths=0.5,
        ax=ax,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Numeric Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, "eda_correlation_heatmap.png")


def _missingness(X: pd.DataFrame) -> None:
    """Visualise missing values if any exist."""
    miss = X.isnull().sum()
    if miss.sum() == 0:
        log.info("No missing values — skipping missingness plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    miss_pct = miss / len(X) * 100
    miss_pct[miss_pct > 0].plot(kind="bar", ax=ax, color="#e05c5c", edgecolor="white")
    ax.set_title("Missing Values by Feature (%)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Missing (%)")
    ax.set_xlabel("Feature")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "eda_missingness.png")
    log.info("Features with missing values:\n%s", miss[miss > 0].to_string())


def run_eda(X_train: pd.DataFrame, y_train: pd.Series) -> None:
    """
    Execute the full EDA suite on the training set only.

    Args:
        X_train: Feature matrix (training split, un-preprocessed).
        y_train: Binary target series (training split).
    """
    log.info("EDA starting — %d training samples, %d features", len(X_train), X_train.shape[1])

    _class_balance(X_train, y_train)
    _numeric_distributions(X_train, y_train)
    _correlation_heatmap(X_train)
    _missingness(X_train)

    log.info("EDA complete. Figures → %s", FIGURES_DIR)
