"""
Model evaluation with clinical metric prioritisation.

Metric selection rationale (documented explicitly for the technical record):
  1. ROC-AUC    — primary model-quality metric; threshold-agnostic ranking.
  2. Recall     — secondary priority; in cardiac screening a missed case (FN)
                  carries far higher cost than a false alarm (FP extra workup).
  3. F1-score   — tie-breaker; balanced harmonic mean of precision and recall.
  4. PR-AUC     — complements ROC-AUC for imbalanced datasets.
  5. Brier      — probabilistic sharpness; lower = more calibrated raw predictions.

Artefacts produced:
  - artifacts/figures/confusion_matrix.png   (best model at recall-optimal threshold)
  - artifacts/figures/roc_curves.png         (all models overlaid)
  - artifacts/reports/metrics.json           (full per-model table + selection rule)
"""

import json
from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, REPORTS_DIR
from src.logger import get_logger

log = get_logger("disease.evaluate")

_MODEL_COLORS = {
    "LogisticRegression": "#3a86ff",
    "RandomForest": "#2dc653",
    "XGBoost": "#ff9f1c",
}


_MIN_THRESHOLD = 0.10   # same floor as calibration.py — prevents degenerate all-positive classifier


def _optimal_recall_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Find the probability threshold that maximises recall subject to two guards:
      1. Precision floor ≥ 0.40 — prevents trivially classifying everyone positive.
      2. Hard minimum threshold = 0.10 — prevents near-zero thresholds that arise
         when probability distributions are compressed toward 0.

    Args:
        y_true:  True binary labels.
        y_proba: Predicted probabilities for the positive class.

    Returns:
        Optimal threshold in [0.10, 1].  Falls back to 0.5 if no threshold
        satisfies the precision floor.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    valid = (precision[:-1] >= 0.40) & (thresholds >= _MIN_THRESHOLD)
    if valid.any():
        idx = np.argmax(recall[:-1][valid])
        return float(thresholds[valid][idx])
    return 0.5


def compute_metrics(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: Optional[float] = None,
) -> dict:
    """
    Compute the full metric suite for one model on the held-out test set.

    Args:
        model:     Fitted sklearn Pipeline.
        X_test:    Test feature matrix.
        y_test:    Test binary labels.
        threshold: Decision threshold; if None, uses recall-optimal threshold.

    Returns:
        Metrics dict including proba array for downstream plotting.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    if threshold is None:
        threshold = _optimal_recall_threshold(y_test.values, y_proba)

    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "threshold": round(threshold, 4),
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
        "pr_auc":    round(average_precision_score(y_test, y_proba), 4),
        "brier":     round(brier_score_loss(y_test, y_proba), 4),
        "_y_proba":  y_proba,   # kept for plotting; stripped before JSON serialisation
        "_y_pred":   y_pred,
    }
    return metrics


def evaluate_all(
    tuned: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict]:
    """
    Evaluate every tuned model and log a leaderboard.

    Args:
        tuned:  Dict of model name → fitted Pipeline.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        Dict of model name → metrics dict (including private _y_proba/_y_pred arrays).
    """
    results: dict[str, dict] = {}
    for name, model in tuned.items():
        m = compute_metrics(model, X_test, y_test)
        results[name] = m
        log.info(
            "%-20s  AUC=%.4f  Recall=%.4f  F1=%.4f  Prec=%.4f  Brier=%.4f  thr=%.3f",
            name, m["roc_auc"], m["recall"], m["f1"], m["precision"], m["brier"], m["threshold"],
        )

    _plot_roc(results, y_test)
    _save_metrics_json(results)
    return results


def select_best_model(
    results: dict[str, dict],
    tuned: dict[str, Pipeline],
) -> tuple[str, Pipeline]:
    """
    Select the best model using the clinical priority rule:
      ROC-AUC (desc) → Recall (desc) → F1 (desc).

    Args:
        results: Output of evaluate_all().
        tuned:   Dict of name → Pipeline.

    Returns:
        (best_name, best_pipeline) tuple.
    """
    ranked = sorted(
        results.keys(),
        key=lambda n: (results[n]["roc_auc"], results[n]["recall"], results[n]["f1"]),
        reverse=True,
    )
    best_name = ranked[0]
    log.info(
        "Best model selected: %s  (AUC=%.4f, Recall=%.4f, F1=%.4f)",
        best_name,
        results[best_name]["roc_auc"],
        results[best_name]["recall"],
        results[best_name]["f1"],
    )
    return best_name, tuned[best_name]


def plot_confusion_matrix(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    threshold: float,
) -> None:
    """
    Save a styled confusion matrix at the recall-optimised threshold.

    Args:
        model:      Fitted model pipeline.
        X_test:     Test features.
        y_test:     Test labels.
        model_name: Name for the plot title.
        threshold:  Decision threshold used for predictions.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    labels = ["No Disease", "Disease"]
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix — {model_name}\n(threshold={threshold:.3f}, recall-optimised)",
        fontsize=11, fontweight="bold",
    )
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")

    tn, fp, fn, tp = cm.ravel()
    ax.text(
        0.5, -0.18,
        f"TN={tn}  FP={fp}  FN={fn}  TP={tp}  |  FN rate={fn/(fn+tp):.2%}",
        transform=ax.transAxes, ha="center", fontsize=8, color="dimgrey",
    )

    plt.tight_layout()
    path = FIGURES_DIR / "confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Confusion matrix → %s  (FN=%d, FP=%d)", path, fn, fp)


def _plot_roc(results: dict[str, dict], y_test: pd.Series) -> None:
    """Multi-model ROC curve overlay."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")

    for name, m in results.items():
        fpr, tpr, _ = roc_curve(y_test, m["_y_proba"])
        color = _MODEL_COLORS.get(name, "grey")
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{name}  AUC={m['roc_auc']:.4f}  Recall={m['recall']:.4f}")

    ax.set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)

    path = FIGURES_DIR / "roc_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("ROC curves → %s", path)


def _save_metrics_json(results: dict[str, dict]) -> None:
    """Persist metrics table to JSON, stripping private array fields."""
    serialisable = {
        "_selection_rule": "ROC-AUC (desc) → Recall (desc) → F1 (desc)",
        "_clinical_rationale": (
            "Recall is prioritised because a false negative (missed cardiac disease) "
            "carries substantially higher clinical cost than a false positive (additional workup)."
        ),
        "models": {},
    }
    for name, m in results.items():
        serialisable["models"][name] = {
            k: v for k, v in m.items() if not k.startswith("_")
        }

    path = REPORTS_DIR / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serialisable, indent=2))
    log.info("Metrics saved → %s", path)
