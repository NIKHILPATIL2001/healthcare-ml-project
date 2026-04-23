"""
Hyperparameter tuning using RandomizedSearchCV.

Scoring: roc_auc (primary) — optimising for ranking quality rather than raw
accuracy is more appropriate for an imbalanced, clinically sensitive task.

Stratified k-fold is mandatory so that every fold reflects the overall class
distribution (303 total rows means a single unlucky fold could flip results).

The returned dict maps model name → best fitted Pipeline (including
preprocessor step), ready for final evaluation on the held-out test set.
"""

import warnings
from typing import Optional

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import (
    CV_FOLDS,
    PARAM_DISTRIBUTIONS,
    RANDOMIZED_SEARCH_N_ITER,
    SEED,
)
from src.logger import get_logger

log = get_logger("disease.tuning")


def tune_single_model(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = RANDOMIZED_SEARCH_N_ITER,
    cv: int = CV_FOLDS,
    seed: int = SEED,
) -> tuple[Pipeline, dict]:
    """
    Run RandomizedSearchCV for a single model pipeline.

    Args:
        name:      Model name key (must match PARAM_DISTRIBUTIONS keys).
        pipeline:  sklearn Pipeline with 'preprocessor' and 'classifier' steps.
        X_train:   Raw training features.
        y_train:   Binary training targets.
        n_iter:    Number of random parameter combinations to try.
        cv:        Number of stratified CV folds.
        seed:      Random seed.

    Returns:
        (best_pipeline, cv_results) where best_pipeline is the re-fitted
        pipeline with the best parameters, and cv_results is a summary dict.
    """
    param_grid = PARAM_DISTRIBUTIONS.get(name)
    if not param_grid:
        log.warning("%s: no param grid defined — using default hyperparameters.", name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X_train, y_train)
        return pipeline, {}

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=min(n_iter, _grid_size(param_grid)),
        scoring="roc_auc",
        cv=cv_splitter,
        refit=True,
        n_jobs=1,
        random_state=seed,
        verbose=0,
        error_score="raise",
    )

    log.info("%s: starting RandomizedSearchCV (n_iter=%d, cv=%d) …", name, n_iter, cv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X_train, y_train)

    log.info(
        "%s: best CV ROC-AUC=%.4f  params=%s",
        name, search.best_score_, search.best_params_,
    )

    cv_results = {
        "best_cv_roc_auc": search.best_score_,
        "best_params": search.best_params_,
    }
    return search.best_estimator_, cv_results


def tune_models(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Pipeline]:
    """
    Tune all model pipelines and return a dict of best estimators.

    Args:
        pipelines: Dict of name → Pipeline from models.build_models().
        X_train:   Raw training features.
        y_train:   Binary training targets.

    Returns:
        Dict of name → best fitted Pipeline.
    """
    tuned: dict[str, Pipeline] = {}
    for name, pipeline in pipelines.items():
        best, cv_res = tune_single_model(name, pipeline, X_train, y_train)
        tuned[name] = best

    log.info("Tuning complete for: %s", list(tuned.keys()))
    return tuned


def _grid_size(param_grid: dict) -> int:
    """Return number of unique combinations in a discrete param grid."""
    from math import prod
    return prod(
        len(v) if isinstance(v, list) else 10
        for v in param_grid.values()
    )
