"""
Model explainability using SHAP with textual interpretation.

SHAP (SHapley Additive exPlanations) provides a game-theoretic attribution
of each feature's contribution to individual predictions.  This is preferred
over simple feature importance for three reasons:
  1. Direction: SHAP values show whether a feature pushes the prediction up or down.
  2. Interaction: tree SHAP captures feature interactions implicitly.
  3. Consistency: unlike permutation importance, SHAP values sum to the prediction gap.

Explainer selection:
  - RandomForest / XGBoost → shap.TreeExplainer (exact, fast)
  - LogisticRegression     → shap.LinearExplainer (exact for linear models)

Fallback: if shap is not installed, permutation_importance is used instead.

Artefacts:
  - artifacts/figures/shap_summary.png       (beeswarm plot)
  - artifacts/figures/shap_bar.png           (mean |SHAP| bar chart)
  - artifacts/reports/shap_interpretation.json (top features + direction + magnitude)
"""

import json
import warnings
from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, REPORTS_DIR
from src.disease.features import get_feature_names
from src.logger import get_logger

log = get_logger("disease.explain")

_TOP_N = 10   # number of features to include in textual interpretation


def explain_model(
    calibrated_model,
    preprocessor,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """
    Compute SHAP values and produce summary figures + textual interpretation.

    Args:
        calibrated_model:  Calibrated best-model Pipeline (or plain Pipeline).
        preprocessor:      Fitted ColumnTransformer for feature name extraction.
        X_test:            Raw test features.
        y_test:            Test labels (used for context only, not for computing SHAP).

    Returns:
        Dict of top-N feature interpretations.
    """
    try:
        import shap
        return _explain_with_shap(calibrated_model, preprocessor, X_test)
    except ImportError:
        log.warning("shap not installed — falling back to permutation importance.")
        return _explain_with_permutation(calibrated_model, X_test, y_test)


def _explain_with_shap(calibrated_model, preprocessor, X_test: pd.DataFrame) -> dict:
    """Run SHAP-based explainability."""
    import shap

    feature_names = get_feature_names(preprocessor)

    # Transform test data using the standalone fitted preprocessor
    X_transformed = preprocessor.transform(X_test)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    X_transformed_df = pd.DataFrame(X_transformed, columns=feature_names[:X_transformed.shape[1]])

    # Extract the inner classifier: unwrap CalibratedClassifierCV → inner pipeline → classifier
    inner_pipeline = _unwrap_calibrated(calibrated_model)
    # If calibration used cv=5, the inner pipeline is the estimator attribute (the template).
    # We need a fitted classifier — use one of the calibrated classifiers' base estimator.
    classifier = _extract_fitted_classifier(calibrated_model, inner_pipeline)

    # Select appropriate explainer
    classifier_type = type(classifier).__name__
    log.info("Computing SHAP values using %s for %s", _explainer_type(classifier_type), classifier_type)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "Forest" in classifier_type or "XGB" in classifier_type or "Gradient" in classifier_type:
            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer.shap_values(X_transformed_df)
            # For binary classifiers, TreeExplainer may return list [class0, class1]
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        else:
            # Linear models
            explainer = shap.LinearExplainer(classifier, X_transformed_df)
            shap_values = explainer.shap_values(X_transformed_df)
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

    shap_values = np.array(shap_values)

    # Mean absolute SHAP per feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:_TOP_N]

    _plot_shap_summary(shap_values, X_transformed_df, feature_names[:X_transformed.shape[1]])
    _plot_shap_bar(mean_abs_shap, feature_names[:X_transformed.shape[1]])

    interpretation = _build_interpretation(
        shap_values, X_transformed_df.values, feature_names[:X_transformed.shape[1]], top_idx
    )
    _save_interpretation(interpretation)
    return interpretation


def _explain_with_permutation(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Fallback to permutation importance when SHAP is unavailable."""
    from sklearn.inspection import permutation_importance

    log.info("Computing permutation importance …")
    result = permutation_importance(
        model, X_test, y_test,
        n_repeats=20, scoring="roc_auc", random_state=42
    )

    importances = result.importances_mean
    feature_names = list(X_test.columns)
    top_idx = np.argsort(importances)[::-1][:_TOP_N]

    fig, ax = plt.subplots(figsize=(8, 5))
    top_names = [feature_names[i] for i in top_idx]
    top_imp = importances[top_idx]
    ax.barh(top_names[::-1], top_imp[::-1], color="#3a86ff")
    ax.set_title("Permutation Importance (ROC-AUC drop)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Decrease in ROC-AUC")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    path = FIGURES_DIR / "shap_bar.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Permutation importance figure → %s", path)

    interpretation = {
        f: {"mean_importance": round(float(importances[i]), 4), "method": "permutation"}
        for i, f in enumerate(feature_names) if i in top_idx
    }
    _save_interpretation(interpretation)
    return interpretation


def _unwrap_calibrated(model):
    """Return the template estimator from CalibratedClassifierCV or model itself."""
    from sklearn.calibration import CalibratedClassifierCV
    if isinstance(model, CalibratedClassifierCV):
        return model.estimator   # the unfitted template Pipeline
    return model


def _extract_fitted_classifier(calibrated_model, inner_pipeline):
    """
    Get a fitted sklearn classifier suitable for SHAP.

    When CalibratedClassifierCV uses cv=5, the fitted classifiers live in
    calibrated_classifiers_[i].estimator (each is a fitted Pipeline clone).
    We take the first one and extract its classifier step.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline as SklearnPipeline

    try:
        if isinstance(calibrated_model, CalibratedClassifierCV):
            # calibrated_classifiers_ is a list of _CalibratedClassifier objects
            fitted_pipeline = calibrated_model.calibrated_classifiers_[0].estimator
            if isinstance(fitted_pipeline, SklearnPipeline):
                return fitted_pipeline.named_steps["classifier"]
            return fitted_pipeline
    except Exception as exc:
        log.warning("Could not extract fitted classifier from calibrated model: %s", exc)

    if isinstance(inner_pipeline, SklearnPipeline):
        return inner_pipeline.named_steps.get("classifier", inner_pipeline)
    return inner_pipeline


def _explainer_type(classifier_type: str) -> str:
    if "Forest" in classifier_type or "XGB" in classifier_type:
        return "TreeExplainer"
    return "LinearExplainer"


def _plot_shap_summary(shap_values: np.ndarray, X_df: pd.DataFrame, feature_names: list) -> None:
    """Beeswarm summary plot.

    Note: shap.summary_plot creates its own figure internally; we must NOT call
    plt.subplots() beforehand or we would create an orphaned, never-closed figure
    (memory leak).  We call plt.gcf() after summary_plot to get a reference to
    the correct figure, then close it explicitly.
    """
    try:
        import shap
        # shap.summary_plot internally calls np.random.seed() which triggers a
        # FutureWarning in NumPy 2.x about the global RNG being deprecated.
        # Suppressed here because: (a) it is a shap-internal implementation detail,
        # (b) the seed is set for reproducible jitter only, and (c) the warning
        # leaks into clean run logs and does not affect correctness.
        with warnings.catch_warnings():
            # shap.summary_plot triggers np.random.seed() which issues a FutureWarning
            # from inside NumPy — the module= filter cannot target it, so we suppress
            # all FutureWarnings for the duration of this single call only.
            warnings.simplefilter("ignore", FutureWarning)
            shap.summary_plot(
                shap_values, X_df,
                feature_names=feature_names,
                show=False, max_display=15,
            )
        fig = plt.gcf()
        plt.tight_layout()
        path = FIGURES_DIR / "shap_summary.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info("SHAP beeswarm → %s", path)
    except Exception as e:
        log.warning("SHAP beeswarm plot failed: %s", e)


def _plot_shap_bar(mean_abs_shap: np.ndarray, feature_names: list) -> None:
    """Mean |SHAP| bar chart for top N features."""
    n = min(_TOP_N, len(feature_names))
    top_idx = np.argsort(mean_abs_shap)[::-1][:n]
    top_names = [feature_names[i] for i in top_idx]
    top_vals = mean_abs_shap[top_idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(top_names[::-1], top_vals[::-1], color="#3a86ff", edgecolor="white")
    ax.set_title(f"Top {n} Features by Mean |SHAP Value|", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value|")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    path = FIGURES_DIR / "shap_bar.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("SHAP bar chart → %s", path)


def _build_interpretation(
    shap_values: np.ndarray,
    X_values: np.ndarray,
    feature_names: list,
    top_idx: np.ndarray,
) -> dict:
    """
    Build a textual interpretation dict for the top N features.

    Direction is determined by the Pearson correlation between the feature
    values and their SHAP values across the test set — positive correlation
    means higher feature value → higher predicted risk.
    """
    interpretation = {}
    for rank, idx in enumerate(top_idx, start=1):
        name = feature_names[idx]
        feat_vals = X_values[:, idx]
        shap_vals = shap_values[:, idx]
        mean_abs = float(np.abs(shap_vals).mean())

        # Direction from correlation sign
        corr = float(np.corrcoef(feat_vals, shap_vals)[0, 1]) if feat_vals.std() > 0 else 0.0
        direction = "increases" if corr > 0 else "decreases"
        sign_str = "↑" if corr > 0 else "↓"

        interpretation[name] = {
            "rank": rank,
            "mean_abs_shap": round(mean_abs, 4),
            "direction": direction,
            "correlation_with_shap": round(corr, 3),
            "summary": (
                f"Higher {name} {direction} predicted risk "
                f"(mean |SHAP|={mean_abs:.3f}, {sign_str} direction, rank #{rank})."
            ),
        }
    return interpretation


def _save_interpretation(interpretation: dict) -> None:
    path = REPORTS_DIR / "shap_interpretation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(interpretation, indent=2))
    log.info("SHAP interpretation → %s", path)

    log.info("Top feature interpretations:")
    for feat, info in interpretation.items():
        if isinstance(info, dict) and "summary" in info:
            log.info("  %s", info["summary"])
