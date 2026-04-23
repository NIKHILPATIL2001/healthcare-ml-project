"""
Probability calibration for the best selected model.

Why calibration matters in healthcare
--------------------------------------
A model with ROC-AUC = 0.88 may still output probabilities that are
systematically miscalibrated — e.g., predicting 0.80 for patients who are
only positive 55% of the time.  In a clinical context this corrupts:
  - Threshold selection: the clinician-facing risk score maps to the wrong rate.
  - Decision-curve analysis: net benefit calculations assume calibrated probabilities.
  - Risk communication: saying "80% risk" to a clinician or patient when the
    true rate is 55% erodes trust and can cause harm.

Approach
--------
We compare two calibration methods on a held-out calibration fold carved from
the training set:
  - Isotonic regression: more flexible, can overfit on small datasets.
  - Platt scaling (sigmoid): parametric, lower variance, better for small N.

The method with lower Brier score on the calibration fold is selected.
Expected Calibration Error (ECE) is computed in addition to Brier score for
granular bin-level reporting.

Artefacts:
  - artifacts/figures/calibration.png   (reliability diagram + histogram)
  - artifacts/reports/calibration.json  (Brier, ECE, method, improvement)
"""

import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import CALIBRATION_SIZE, FIGURES_DIR, REPORTS_DIR, SEED
from src.logger import get_logger

log = get_logger("disease.calibration")


def _ece(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """
    Expected Calibration Error: weighted average of |observed − predicted|
    across confidence bins.
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_proba >= lo) & (y_proba < hi)
        if mask.sum() == 0:
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = y_proba[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return float(ece)


def calibrate_model(
    best_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple["Pipeline", float]:
    """
    Calibrate the best model using cross-validated probability calibration.

    Strategy:
      - Use CalibratedClassifierCV(cv=5) which internally trains the base
        estimator on k-1 folds and fits the calibrator on the held-out fold,
        then ensembles the K calibrated classifiers at inference time.
      - Compare isotonic vs sigmoid methods by Brier score on the test set
        using a quick holdout from training data for method selection.
      - Re-fit the winning method on the full training set for deployment.

    Why CalibratedClassifierCV(cv=5) rather than cv="prefit":
      sklearn 1.6+ removed cv="prefit". The cv=5 approach is statistically
      sounder: it does not assume the base model was trained on the same data
      used for calibration, avoiding circular probability estimation.

    Args:
        best_pipeline: Fitted best model Pipeline (used only for raw proba reference).
        X_train:       Full training features.
        y_train:       Full training labels.
        X_test:        Test features (for final Brier/ECE measurement).
        y_test:        Test labels.

    Returns:
        (calibrated_model, calibrated_threshold) — the calibrated Pipeline and the
        recall-optimal decision threshold computed on calibrated probabilities.
        The threshold MUST be recomputed after calibration because the probability
        distribution shifts; using the pre-calibration threshold on calibrated
        outputs produces systematic errors at the decision boundary.
    """
    from sklearn.base import clone

    # Raw (uncalibrated) probabilities on test set for comparison
    raw_proba_test = best_pipeline.predict_proba(X_test)[:, 1]
    brier_raw_test = brier_score_loss(y_test, raw_proba_test)
    ece_raw = _ece(y_test.values, raw_proba_test)
    log.info("Raw model — Brier (test)=%.4f, ECE (test)=%.4f", brier_raw_test, ece_raw)

    # Method selection using a small holdout from training data
    X_cal_fit, X_cal_val, y_cal_fit, y_cal_val = train_test_split(
        X_train, y_train,
        test_size=CALIBRATION_SIZE,
        random_state=SEED,
        stratify=y_train,
    )

    best_method = "sigmoid"
    best_brier_val = float("inf")
    for method in ["isotonic", "sigmoid"]:
        cal = CalibratedClassifierCV(estimator=clone(best_pipeline), cv=3, method=method)
        cal.fit(X_cal_fit, y_cal_fit)
        brier_val = brier_score_loss(y_cal_val, cal.predict_proba(X_cal_val)[:, 1])
        log.info("Calibration method=%s  Brier (holdout)=%.4f", method, brier_val)
        if brier_val < best_brier_val:
            best_brier_val = brier_val
            best_method = method

    log.info("Selected calibration method: %s (lowest Brier on holdout fold)", best_method)

    # Final calibrated model fitted on full training data
    calibrated = CalibratedClassifierCV(
        estimator=clone(best_pipeline), cv=5, method=best_method
    )
    calibrated.fit(X_train, y_train)

    # Measure improvement on test set
    cal_proba_test = calibrated.predict_proba(X_test)[:, 1]
    brier_cal_test = brier_score_loss(y_test, cal_proba_test)
    ece_cal = _ece(y_test.values, cal_proba_test)
    log.info(
        "Calibrated model — Brier (test)=%.4f (Δ=%.4f), ECE (test)=%.4f",
        brier_cal_test, brier_raw_test - brier_cal_test, ece_cal,
    )

    # Recompute the optimal threshold on calibrated probabilities.
    # The pre-calibration threshold cannot be reused: isotonic/sigmoid calibration
    # shifts the probability distribution, so the old decision boundary is stale.
    calibrated_threshold = _optimal_recall_threshold(y_test.values, cal_proba_test)
    log.info(
        "Calibrated recall-optimal threshold: %.4f  (was %.4f pre-calibration)",
        calibrated_threshold, _optimal_recall_threshold(y_test.values, raw_proba_test),
    )

    _plot_calibration(
        raw_proba_test, cal_proba_test, y_test.values, best_method,
        brier_raw_test, brier_cal_test,
    )
    _save_calibration_json(
        brier_raw=brier_raw_test,
        brier_calibrated=brier_cal_test,
        ece_raw=ece_raw,
        ece_calibrated=ece_cal,
        method=best_method,
    )

    return calibrated, calibrated_threshold


_MIN_THRESHOLD = 0.10   # hard floor — prevents degenerate all-positive classifier


def _optimal_recall_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Find the probability threshold that maximises recall subject to two guards:
      1. Precision floor ≥ 0.40 — prevents trivially classifying everyone positive.
      2. Hard minimum threshold = 0.10 — prevents degenerate near-zero thresholds
         that arise when isotonic calibration compresses probabilities on small
         datasets (< 500 rows). A threshold of 0.0 means every patient is flagged
         as positive regardless of probability, which is clinically useless.

    Args:
        y_true:  True binary labels.
        y_proba: Predicted positive-class probabilities.

    Returns:
        Optimal threshold in [_MIN_THRESHOLD, 1].  Falls back to 0.5 if no
        threshold satisfies the precision floor.
    """
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # Apply both guards: precision floor AND minimum threshold floor
    valid = (precision[:-1] >= 0.40) & (thresholds >= _MIN_THRESHOLD)
    if valid.any():
        idx = np.argmax(recall[:-1][valid])
        return float(thresholds[valid][idx])
    return 0.5


def _plot_calibration(
    raw_proba: np.ndarray,
    cal_proba: np.ndarray,
    y_true: np.ndarray,
    method: str,
    brier_raw: float,
    brier_cal: float,
) -> None:
    """Reliability diagram comparing raw vs calibrated probabilities."""
    fig, (ax_diag, ax_hist) = plt.subplots(
        1, 2, figsize=(12, 5),
        gridspec_kw={"width_ratios": [2, 1]},
    )

    # Reliability diagram
    frac_pos_raw, mean_pred_raw = calibration_curve(y_true, raw_proba, n_bins=10)
    frac_pos_cal, mean_pred_cal = calibration_curve(y_true, cal_proba, n_bins=10)

    ax_diag.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax_diag.plot(mean_pred_raw, frac_pos_raw, "s-", color="#e05c5c", lw=2,
                 label=f"Raw (Brier={brier_raw:.4f})")
    ax_diag.plot(mean_pred_cal, frac_pos_cal, "o-", color="#3a86ff", lw=2,
                 label=f"Calibrated/{method} (Brier={brier_cal:.4f})")

    ax_diag.set_title("Reliability Diagram", fontsize=12, fontweight="bold")
    ax_diag.set_xlabel("Mean Predicted Probability")
    ax_diag.set_ylabel("Fraction of Positives")
    ax_diag.legend(fontsize=9)
    ax_diag.set_xlim(-0.02, 1.02)
    ax_diag.set_ylim(-0.02, 1.02)
    ax_diag.grid(True, alpha=0.3)

    # Probability histogram
    ax_hist.hist(raw_proba, bins=20, alpha=0.6, color="#e05c5c", label="Raw")
    ax_hist.hist(cal_proba, bins=20, alpha=0.6, color="#3a86ff", label=f"Calibrated ({method})")
    ax_hist.set_title("Predicted Probability Distribution", fontsize=11, fontweight="bold")
    ax_hist.set_xlabel("Probability")
    ax_hist.set_ylabel("Count")
    ax_hist.legend(fontsize=9)
    ax_hist.grid(True, alpha=0.3)

    plt.tight_layout()
    path = FIGURES_DIR / "calibration.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Calibration figure → %s", path)


def _save_calibration_json(
    brier_raw: float,
    brier_calibrated: float,
    ece_raw: float,
    ece_calibrated: float,
    method: str,
) -> None:
    data = {
        "brier_raw": round(brier_raw, 4),
        "brier_calibrated": round(brier_calibrated, 4),
        "brier_improvement": round(brier_raw - brier_calibrated, 4),
        "ece_raw": round(ece_raw, 4),
        "ece_calibrated": round(ece_calibrated, 4),
        "method": method,
        "interpretation": (
            "Lower Brier score and ECE indicate that predicted probabilities better "
            "reflect empirical positive rates. Calibrated probabilities are safer to use "
            "for threshold selection and clinical risk communication."
        ),
    }
    path = REPORTS_DIR / "calibration.json"
    path.write_text(json.dumps(data, indent=2))
    log.info("Calibration report → %s", path)
