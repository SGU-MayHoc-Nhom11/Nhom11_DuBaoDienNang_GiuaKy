"""Fold-local preprocessing and Train-only CV for household power models.

All estimators impute remaining numeric missing values with the median learned
from the training portion of the current fold. Linear Regression additionally
standardizes features; tree models do not require scaling.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET_COLUMN = "target_t_plus_1"
ORIGIN_COLUMN = "forecast_origin"
RANDOM_STATE = 42
TRAIN_END_EXCLUSIVE = pd.Timestamp("2009-12-01 00:00:00")


def prepare_train(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select observed labels whose target hour falls in Dec 2006–Nov 2009.

    ``forecast_origin`` is t while the label is at t+1, so the split is made
    by label timestamp. Rows with missing labels are excluded from fitting/CV;
    feature NaNs are retained for fold-local imputation.
    """
    frame = features.copy()
    if ORIGIN_COLUMN in frame.columns:
        origin = pd.DatetimeIndex(pd.to_datetime(frame.pop(ORIGIN_COLUMN), errors="raise"))
    elif isinstance(frame.index, pd.DatetimeIndex):
        origin = pd.DatetimeIndex(frame.index)
    else:
        raise ValueError("features must contain forecast_origin or use a DatetimeIndex")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    target_time = origin + pd.Timedelta(hours=1)
    train_period_mask = target_time < TRAIN_END_EXCLUSIVE
    # Restrict to Train before checking target missingness or building CV data.
    frame = frame.loc[train_period_mask].copy()
    origin = origin[train_period_mask]
    y_train = pd.to_numeric(frame.pop(TARGET_COLUMN), errors="coerce")
    observed_label_mask = y_train.notna()
    X_train = frame.loc[observed_label_mask].copy()
    y_train = y_train.loc[observed_label_mask].copy()
    X_train.index = origin[observed_label_mask]
    y_train.index = origin[observed_label_mask]
    if X_train.empty:
        raise ValueError("No observed training labels found in the configured period.")
    if not X_train.index.is_monotonic_increasing:
        raise ValueError("Training rows must be chronological for TimeSeriesSplit.")
    return X_train, y_train


def build_pipelines() -> dict[str, Pipeline]:
    """Return the agreed default RF/XGBoost pipelines and LR preprocessing.

    Median imputation is inside each Pipeline, so cross-validation fits it
    separately on each fold's training partition. StandardScaler is used only
    for Linear Regression. Random state 42 follows the project convention.
    """
    median_imputer = lambda: SimpleImputer(strategy="median", keep_empty_features=True)
    pipelines: dict[str, Pipeline] = {
        "Linear Regression": Pipeline(
            [
                ("imputer", median_imputer()),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest (default)": Pipeline(
            [
                ("imputer", median_imputer()),
                ("model", RandomForestRegressor(random_state=RANDOM_STATE)),
            ]
        ),
    }
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "XGBoost is required for this experiment. Install it with `python -m pip install xgboost`."
        ) from exc
    pipelines["XGBoost (default)"] = Pipeline(
        [
            ("imputer", median_imputer()),
            ("model", XGBRegressor(random_state=RANDOM_STATE)),
        ]
    )
    return pipelines


def evaluate_train_cv(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Evaluate one fixed estimator on Train with chronological 5-fold CV."""
    splitter = TimeSeriesSplit(n_splits=n_splits)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    started = perf_counter()
    cv = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=splitter,
        scoring=scoring,
        return_train_score=False,
        n_jobs=1,
        error_score="raise",
    )
    elapsed = perf_counter() - started
    result: dict[str, Any] = {
        "evaluation_set": "CV-Train",
        "n_splits": n_splits,
        "elapsed_seconds": elapsed,
        "fold_rmse": -cv["test_rmse"],
        "fold_mae": -cv["test_mae"],
        "fold_r2": cv["test_r2"],
        "mean_rmse": float((-cv["test_rmse"]).mean()),
        "std_rmse": float((-cv["test_rmse"]).std(ddof=1)),
        "mean_mae": float((-cv["test_mae"]).mean()),
        "mean_r2": float(cv["test_r2"].mean()),
        "fit_seconds_by_fold": cv["fit_time"],
    }
    return result


def tune_xgboost_train_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_splits: int = 5,
    param_grid: dict[str, list[Any]] | None = None,
) -> tuple[GridSearchCV, float]:
    """Tune a small XGBoost grid using only chronological CV folds in Train.

    The imputer remains inside the estimator pipeline, so each candidate/fold
    learns medians only from that fold's training partition. The best pipeline
    is refit on all Train by GridSearchCV after selection by mean CV RMSE.
    """
    if param_grid is None:
        param_grid = {
            "model__n_estimators": [100, 200],
            "model__max_depth": [3, 6],
            "model__learning_rate": [0.05, 0.1],
        }
    pipelines = build_pipelines()
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    search = GridSearchCV(
        estimator=pipelines["XGBoost (default)"],
        param_grid=param_grid,
        scoring=scoring,
        refit="rmse",
        cv=TimeSeriesSplit(n_splits=n_splits),
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
        verbose=0,
    )
    started = perf_counter()
    search.fit(X_train, y_train)
    elapsed = perf_counter() - started
    return search, elapsed
