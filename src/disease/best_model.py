"""
Model persistence and versioning.

All artefacts for the selected model are written to artifacts/models/v1/.
The version folder is designed to be self-contained: given only this folder,
the inference layer can reconstruct the full input schema, preprocessing,
and calibrated model without re-running training.

Artefacts:
  model.joblib           — calibrated best-model Pipeline
  preprocessor.joblib    — fitted ColumnTransformer (for standalone use)
  feature_names.json     — raw input columns + post-transform feature names
  metadata.json          — training provenance record
"""

import json
import subprocess
from datetime import datetime, timezone

import joblib
import sklearn

from src.config import MODELS_DIR, SEED
from src.disease.features import get_feature_names
from src.logger import get_logger

log = get_logger("disease.best_model")


def _git_sha() -> str:
    """Return the current HEAD commit SHA (short), or 'unknown'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def save_best_model(
    calibrated_model,
    preprocessor,
    model_name: str,
    metrics: dict,
) -> None:
    """
    Persist the calibrated model and all associated artefacts to MODELS_DIR.

    Args:
        calibrated_model: Calibrated best-model Pipeline (CalibratedClassifierCV).
        preprocessor:     Fitted ColumnTransformer from the training run.
        model_name:       String name of the selected model class.
        metrics:          Metrics dict from evaluate.compute_metrics().
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model weights
    model_path = MODELS_DIR / "model.joblib"
    joblib.dump(calibrated_model, model_path)
    log.info("Model saved → %s", model_path)

    # 2. Preprocessor (for standalone downstream use)
    preprocessor_path = MODELS_DIR / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    log.info("Preprocessor saved → %s", preprocessor_path)

    # 3. Feature names
    feature_names = get_feature_names(preprocessor)
    feature_names_path = MODELS_DIR / "feature_names.json"
    feature_names_path.write_text(json.dumps({
        "raw_input_columns": _get_raw_columns(preprocessor),
        "transformed_feature_names": feature_names,
        "n_transformed_features": len(feature_names),
    }, indent=2))
    log.info("Feature names saved → %s", feature_names_path)

    # 4. Metadata / provenance record
    clean_metrics = {k: v for k, v in metrics.items() if not k.startswith("_")}
    metadata = {
        "model_class": model_name,
        "version": "v1",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "sklearn_version": sklearn.__version__,
        "random_seed": SEED,
        "selection_rule": "ROC-AUC (desc) → Recall (desc) → F1 (desc)",
        "calibration_method": _get_calibration_method(calibrated_model),
        "test_metrics": clean_metrics,
        "artifact_paths": {
            "model": str(model_path),
            "preprocessor": str(preprocessor_path),
            "feature_names": str(feature_names_path),
        },
    }
    metadata_path = MODELS_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
    log.info("Metadata saved → %s", metadata_path)
    log.info(
        "Model versioning complete — all artifacts in %s  "
        "(AUC=%.4f, Recall=%.4f, F1=%.4f)",
        MODELS_DIR,
        clean_metrics.get("roc_auc", 0),
        clean_metrics.get("recall", 0),
        clean_metrics.get("f1", 0),
    )


def _get_raw_columns(preprocessor) -> list[str]:
    """Extract raw input column names from the ColumnTransformer."""
    cols = []
    for _, _, feature_list in preprocessor.transformers_:
        if isinstance(feature_list, list):
            cols.extend(feature_list)
    return cols


def _get_calibration_method(model) -> str:
    """Extract calibration method name from a CalibratedClassifierCV."""
    try:
        from sklearn.calibration import CalibratedClassifierCV
        if isinstance(model, CalibratedClassifierCV):
            return model.method
    except Exception:
        pass
    return "none"
