"""
MODULE 8: MODEL OPTIMIZATION
==============================
GridSearchCV hyperparameter tuning for all three models.
Called by Module 4 during training.

Search spaces:
  RandomForest  — n_estimators, max_depth, min_samples_split
  XGBoost       — n_estimators, max_depth, learning_rate, subsample
  Logistic      — C, solver, max_iter

Uses TimeSeriesSplit (not random CV) to respect temporal ordering.
"""

import logging
import numpy as np
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)

# Number of folds for TimeSeriesSplit — respects time ordering
N_CV_FOLDS = 3


def _tscv():
    return TimeSeriesSplit(n_splits=N_CV_FOLDS)


def tune_random_forest(X_train, y_train) -> RandomForestRegressor:
    """GridSearchCV over RandomForestRegressor hyperparameters."""
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth":    [5, 10, None],
        "min_samples_split": [2, 5, 10],
    }
    base = RandomForestRegressor(random_state=42, n_jobs=-1)
    search = GridSearchCV(
        base, param_grid,
        cv=_tscv(),
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    search.fit(X_train, y_train)
    logger.info(f"RF best params : {search.best_params_}  |  "
                f"CV MSE: {-search.best_score_:.6f}")
    return search.best_estimator_


def tune_xgboost(X_train, y_train) -> XGBRegressor:
    """GridSearchCV over XGBoost hyperparameters."""
    param_grid = {
        "n_estimators":  [100, 200, 300],
        "max_depth":     [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample":     [0.7, 1.0],
    }
    base = XGBRegressor(
        random_state=42,
        n_jobs=-1,
        verbosity=0,
        eval_metric="rmse",
    )
    search = GridSearchCV(
        base, param_grid,
        cv=_tscv(),
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    search.fit(X_train, y_train)
    logger.info(f"XGB best params: {search.best_params_}  |  "
                f"CV MSE: {-search.best_score_:.6f}")
    return search.best_estimator_


def tune_logistic(X_train, y_train_direction) -> LogisticRegression:
    """GridSearchCV over LogisticRegression hyperparameters."""
    param_grid = {
        "C":        [0.01, 0.1, 1.0, 10.0],
        "solver":   ["lbfgs", "saga"],
        "max_iter": [500, 1000],
    }
    base = LogisticRegression(random_state=42, n_jobs=-1)
    search = GridSearchCV(
        base, param_grid,
        cv=_tscv(),
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    search.fit(X_train, y_train_direction)
    logger.info(f"LR  best params: {search.best_params_}  |  "
                f"CV Acc: {search.best_score_:.4f}")
    return search.best_estimator_
