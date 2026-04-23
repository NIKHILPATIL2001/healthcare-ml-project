"""
Model factory for the disease prediction pipeline.

Each model is wrapped in an sklearn Pipeline that embeds the preprocessor as
the first step.  This ensures:
  - Identical preprocessing in CV folds (no leakage)
  - A single serialisable object for deployment
  - Clean parameter naming for hyperparameter search (classifier__param)

XGBoost is imported with a graceful fallback — if the library is not installed
the model is omitted from the returned dict and a warning is logged rather than
crashing the pipeline.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from src.logger import get_logger

log = get_logger("disease.models")


def build_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    """
    Build a dict of sklearn Pipelines, each with the shared preprocessor.

    Args:
        preprocessor: Fitted ColumnTransformer from features.build_preprocessor().

    Returns:
        Dict mapping model name → Pipeline(preprocessor, classifier).
        The preprocessor is cloned into each pipeline so tuning one does not
        affect the others.
    """
    from sklearn.base import clone

    models: dict[str, Pipeline] = {
        "LogisticRegression": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", LogisticRegression(
                random_state=42,
                max_iter=500,
            )),
        ]),
        "RandomForest": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(
                random_state=42,
                n_jobs=1,
            )),
        ]),
    }

    try:
        from xgboost import XGBClassifier  # type: ignore
        models["XGBoost"] = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", XGBClassifier(
                random_state=42,
                eval_metric="logloss",
                verbosity=0,
                n_jobs=1,
            )),
        ])
        log.info("XGBoost available and added to model pool.")
    except ImportError:
        log.warning("xgboost not installed — XGBoost model will be skipped.")

    log.info("Model pool: %s", list(models.keys()))
    return models
