"""
UCI Heart Disease (Cleveland) data loading, cleaning, and splitting.

Data source
-----------
Primary:  ucimlrepo Python package (fetches from UCI ML Repository API).
Fallback: Direct CSV download from UCI archive.

The Cleveland subset has 303 rows and 13 features + 1 target.  The `num`
column encodes disease severity 0–4; we binarise to {0: no disease, 1: disease}
following the standard protocol used in the literature.

Missing values are represented as '?' in the raw CSV and become NaN after
parsing.  Imputation is handled downstream in the ColumnTransformer to avoid
train-time leakage.
"""

import io
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR,
    HEART_CSV_PATH,
    HEART_CSV_URL,
    SEED,
    TEST_SIZE,
)
from src.logger import get_logger

log = get_logger("disease.data")

# Raw column names as specified in the UCI schema
_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

# Categorical features (ordinal-coded integers in this dataset)
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

# Continuous features
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]


def _fetch_from_ucimlrepo() -> Optional[pd.DataFrame]:
    """
    Attempt to download data via the ucimlrepo library.

    Returns:
        DataFrame on success, None if the library is unavailable or request fails.
    """
    try:
        from ucimlrepo import fetch_ucirepo  # type: ignore
        heart_disease = fetch_ucirepo(id=45)
        X = heart_disease.data.features
        y = heart_disease.data.targets
        df = pd.concat([X, y], axis=1)
        # Normalise target column name
        if "num" not in df.columns:
            target_col = y.columns[0]
            df = df.rename(columns={target_col: "num"})
        log.info("Data fetched via ucimlrepo: %d rows × %d cols", *df.shape)
        return df
    except Exception as exc:
        log.warning("ucimlrepo fetch failed (%s); falling back to CSV download.", exc)
        return None


def _fetch_from_url() -> pd.DataFrame:
    """Download raw CSV from UCI archive and parse."""
    import urllib.request
    log.info("Downloading Cleveland Heart Disease CSV from UCI …")
    with urllib.request.urlopen(HEART_CSV_URL, timeout=30) as resp:
        raw = resp.read().decode("utf-8")

    df = pd.read_csv(
        io.StringIO(raw),
        header=None,
        names=_COLUMNS,
        na_values="?",
    )
    log.info("CSV downloaded: %d rows × %d cols", *df.shape)
    return df


def _load_raw() -> pd.DataFrame:
    """Load from cache, ucimlrepo, or direct URL (in that priority order)."""
    if HEART_CSV_PATH.exists():
        log.info("Loading from cache: %s", HEART_CSV_PATH)
        df = pd.read_csv(HEART_CSV_PATH)
        # Ensure target column exists in cached file
        if "num" not in df.columns and "target" in df.columns:
            df = df.rename(columns={"target": "num"})
        return df

    df = _fetch_from_ucimlrepo()
    if df is None:
        df = _fetch_from_url()

    HEART_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(HEART_CSV_PATH, index=False)
    log.info("Raw data cached → %s", HEART_CSV_PATH)
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply minimal cleaning that is safe to do before the train/test split.

    - Binarise target: 0 = no disease, 1 = disease (any grade 1–4)
    - Convert `ca` and `thal` from object→float if they were parsed as strings
      (happens with the URL fallback)
    - Log missing-value summary
    """
    # Handle possible object-type columns from CSV parsing
    for col in ["ca", "thal"]:
        if col in df.columns and df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Binarise target
    df = df.copy()
    df["target"] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])

    missing = df.isnull().sum()
    if missing.any():
        log.info("Missing values:\n%s", missing[missing > 0].to_string())
    else:
        log.info("No missing values detected.")

    log.info(
        "Target distribution: %s  (%.1f%% positive)",
        df["target"].value_counts().to_dict(),
        df["target"].mean() * 100,
    )
    return df


def load_and_prepare(
    test_size: float = TEST_SIZE,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Full data loading, cleaning, and stratified train/test split.

    Args:
        test_size: Fraction of data reserved for the held-out test set.
        seed:      Random seed for reproducibility.

    Returns:
        (X_train, X_test, y_train, y_test) — raw (un-preprocessed) DataFrames
        and Series.  Preprocessing (imputation, scaling, encoding) is applied
        later inside the sklearn Pipeline to prevent leakage.
    """
    df = _load_raw()
    df = _clean(df)

    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    # Only keep columns that exist in the loaded data
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    log.info(
        "Split — train: %d rows (%.1f%% positive)  test: %d rows (%.1f%% positive)",
        len(X_train), y_train.mean() * 100,
        len(X_test),  y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test
