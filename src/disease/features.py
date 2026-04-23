"""
Feature engineering and preprocessing pipeline.

Design choices:
  - ColumnTransformer separates numeric and categorical treatment cleanly.
  - Numeric: median imputation (robust to outliers) + StandardScaler.
  - Categorical: most-frequent imputation + OneHotEncoder (handle_unknown="ignore"
    prevents inference-time crashes on unseen categories).
  - IQR-based outlier flag columns for three clinically flagged features
    (chol, trestbps, oldpeak) — adds a binary signal without removing rows,
    which would shrink an already small dataset.
  - The preprocessor is fit only on training data then applied to both train
    and test sets to prevent data leakage.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.disease.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.logger import get_logger

log = get_logger("disease.features")

# Features where IQR-based outlier flags are added as additional columns
_OUTLIER_FLAG_COLS = ["chol", "trestbps", "oldpeak"]


class OutlierFlagger(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that emits binary IQR outlier flags.

    Receives a 2-D numeric array (one column per flagged feature) and outputs
    a same-shape binary array where 1 = outside [Q1 - k*IQR, Q3 + k*IQR].

    IQR bounds are computed on the training data only (fit), then applied at
    transform time to prevent leakage.  Inherits from BaseEstimator so that
    clone() and get_params() work correctly inside sklearn Pipelines.

    `get_feature_names_out` is implemented so that sklearn's Pipeline and
    ColumnTransformer can propagate feature names through this step.
    """

    def __init__(self, iqr_factor: float = 1.5) -> None:
        self.iqr_factor = iqr_factor

    def fit(self, X: np.ndarray, y=None) -> "OutlierFlagger":
        X = np.asarray(X, dtype=float)
        self.bounds_: list[tuple[float, float]] = []
        self.n_features_in_ = X.shape[1]
        for i in range(X.shape[1]):
            col = X[:, i]
            q1, q3 = np.nanpercentile(col, [25, 75])
            iqr = q3 - q1
            self.bounds_.append((q1 - self.iqr_factor * iqr, q3 + self.iqr_factor * iqr))
        return self

    def transform(self, X: np.ndarray, y=None) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        flags = np.zeros_like(X, dtype=int)
        for i, (lo, hi) in enumerate(self.bounds_):
            flags[:, i] = ((X[:, i] < lo) | (X[:, i] > hi)).astype(int)
        return flags

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output feature names required by sklearn's Pipeline name propagation."""
        if input_features is not None:
            return np.array([f"{f}_outlier" for f in input_features])
        return np.array([f"x{i}_outlier" for i in range(len(self.bounds_))])


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """
    Construct and fit a ColumnTransformer on the training data.

    Transformers (in output order):
      1. numeric      — median imputation + StandardScaler for all continuous features
      2. categorical  — mode imputation + OneHotEncoder for ordinal-coded integer columns
      3. outlier_flags — IQR-based binary flag columns for clinically flagged features
                         (chol, trestbps, oldpeak) piped through median imputation first
                         so NaN values don't break the IQR computation at transform time.

    Args:
        X_train: Raw training feature matrix.

    Returns:
        Fitted ColumnTransformer ready to be embedded in a Pipeline.
    """
    numeric_cols = [c for c in NUMERIC_FEATURES if c in X_train.columns]
    categorical_cols = [c for c in CATEGORICAL_FEATURES if c in X_train.columns]
    outlier_cols = [c for c in _OUTLIER_FLAG_COLS if c in X_train.columns]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # Median-impute before flagging so that NaNs don't propagate as False (non-outlier)
    outlier_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("flagger", OutlierFlagger()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
            ("outlier_flags", outlier_pipeline, outlier_cols),
        ],
        remainder="drop",
    )

    preprocessor.fit(X_train)

    n_numeric_out = len(numeric_cols)
    cat_enc = preprocessor.named_transformers_["categorical"]["encoder"]
    n_cat_out = sum(len(c) for c in cat_enc.categories_)
    n_flag_out = len(outlier_cols)
    log.info(
        "Preprocessor fitted — %d numeric + %d categorical + %d outlier flags → %d total features",
        n_numeric_out, n_cat_out, n_flag_out, n_numeric_out + n_cat_out + n_flag_out,
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """
    Extract post-transform feature names from a fitted ColumnTransformer.

    Args:
        preprocessor: Fitted ColumnTransformer.

    Returns:
        List of feature name strings in the order they appear after transform.
    """
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        # Fallback: build names manually
        names = []
        for name, transformer, cols in preprocessor.transformers_:
            if hasattr(transformer, "get_feature_names_out"):
                names.extend(transformer.get_feature_names_out(cols))
            else:
                names.extend(cols)
        return names
