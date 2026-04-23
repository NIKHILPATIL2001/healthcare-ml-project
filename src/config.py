"""
Central configuration: paths, seeds, hyperparameter grids.

All paths are absolute so modules import config without needing CWD awareness.
"""

import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
MODELS_DIR = ARTIFACTS_DIR / "models" / "v1"
SAMPLES_DIR = ROOT / "samples"

for _d in [DATA_DIR, FIGURES_DIR, REPORTS_DIR, MODELS_DIR, SAMPLES_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Seed random, numpy, and torch (CPU + CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Disease model — data
# ---------------------------------------------------------------------------
HEART_CSV_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
)
HEART_CSV_PATH = DATA_DIR / "heart.csv"

TEST_SIZE = 0.20
CALIBRATION_SIZE = 0.15   # fraction of training set reserved for calibration

# ---------------------------------------------------------------------------
# Disease model — hyperparameter search grids
# ---------------------------------------------------------------------------
PARAM_DISTRIBUTIONS = {
    "LogisticRegression": {
        "classifier__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "classifier__solver": ["lbfgs"],
        "classifier__max_iter": [500],
    },
    "RandomForest": {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [None, 5, 10, 15],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2"],
    },
    "XGBoost": {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [3, 5, 7],
        "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "classifier__subsample": [0.7, 0.8, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 1.0],
        "classifier__reg_alpha": [0, 0.1, 1],
        "classifier__reg_lambda": [1, 5, 10],
    },
}

RANDOMIZED_SEARCH_N_ITER = 20
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# CNN — training defaults
# ---------------------------------------------------------------------------
CNN_EPOCHS = 50
CNN_BATCH_SIZE = 64
CNN_LR = 1e-3
CNN_WEIGHT_DECAY = 1e-4
CNN_IMAGE_SIZE = 64
CNN_EARLY_STOPPING_PATIENCE = 7
CNN_SCHEDULER = "plateau"   # "plateau" | "step"
CNN_STEP_LR_STEP = 10
CNN_STEP_LR_GAMMA = 0.5
CNN_PLATEAU_PATIENCE = 4
CNN_PLATEAU_FACTOR = 0.5
