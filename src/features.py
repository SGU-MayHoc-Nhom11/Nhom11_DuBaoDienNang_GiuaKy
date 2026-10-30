"""Draft feature construction for one-hour-ahead household power forecasting.

Input convention
----------------
``hourly`` contains one row per chronological hour, indexed by the last
observed hour t. For a row indexed by t, measurement-derived features use
observations through t and the label is the target at t + 1. Calendar
features are built for t + 1 because that calendar is known in advance.

This Day 1 draft only constructs features and the target. It does not impute
missing values, scale features, fit models, or select models. Missing target
values remain missing and must not be imputed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_COLUMN = "Global_active_power"
TARGET_NAME = "target_t_plus_1"
LAG_HOURS = (1, 24, 168)
ROLLING_HOURS = (3, 24, 168)


def _with_hourly_datetime_index(hourly: pd.DataFrame) -> pd.DataFrame:
    """Return a copy indexed by a regular, increasing hourly DatetimeIndex.

    Accepted inputs have a DatetimeIndex, a ``timestamp``/``datetime`` column,
    or the raw ``Date`` and ``Time`` columns. No rows are silently sorted or
    resampled here; those are upstream data-preparation responsibilities.
    """
    frame = hourly.copy()

    if isinstance(frame.index, pd.DatetimeIndex):
        index = pd.DatetimeIndex(frame.index)
    elif "timestamp" in frame.columns:
        index = pd.DatetimeIndex(pd.to_datetime(frame.pop("timestamp"), errors="raise"))
    elif "datetime" in frame.columns:
        index = pd.DatetimeIndex(pd.to_datetime(frame.pop("datetime"), errors="raise"))
    elif {"Date", "Time"}.issubset(frame.columns):
        date_time = frame.pop("Date").astype(str) + " " + frame.pop("Time").astype(str)
        index = pd.DatetimeIndex(
            pd.to_datetime(date_time, format="%d/%m/%Y %H:%M:%S", errors="raise")
        )
    else:
        raise ValueError(
            "Expected a DatetimeIndex, a timestamp/datetime column, or Date and Time columns."
        )

    if len(index) == 0:
        raise ValueError("The hourly input is empty.")
    if index.has_duplicates:
        raise ValueError("The hourly input contains duplicate timestamps.")
    if not index.is_monotonic_increasing:
        raise ValueError("The hourly input must already be in chronological order.")

    expected = pd.date_range(start=index[0], periods=len(index), freq="h")
    if not index.equals(expected):
        raise ValueError("The hourly input must contain one row for every consecutive hour.")

    frame.index = index
    frame.index.name = "timestamp"
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Missing required target source column: {TARGET_COLUMN}")
    return frame


def make_supervised_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Build one-hour-ahead target lags, rolling summaries, and calendar fields.

    Rows are indexed by the forecast origin hour t. ``target_t_plus_1`` is
    the observed hourly mean at t + 1. The one-hour lag is the observation
    at t; the 24-hour and 168-hour lags are observations at t - 24 and
    t - 168. Rolling features end at t, and calendar features describe t + 1.

    Missing feature values at the start of the series and around missing
    measurements are intentionally left as NaN for the later preprocessing
    stage. The target is never filled.
    """
    frame = _with_hourly_datetime_index(hourly)
    target = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")

    features: dict[str, pd.Series] = {}

    # The forecast origin is t: the last observed hour is the 1-hour lag.
    lag_shifts = {1: 0, 24: 24, 168: 168}
    for lag in LAG_HOURS:
        features[f"power_lag_{lag}h"] = target.shift(lag_shifts[lag])

    # The row is indexed by t, so a trailing window naturally ends at t.
    for window in ROLLING_HOURS:
        rolling = target.rolling(
            window=window,
            min_periods=window,
        )
        features[f"power_rolling_mean_{window}h"] = rolling.mean()
        features[f"power_rolling_std_{window}h"] = rolling.std()

    forecast_time = frame.index + pd.Timedelta(hours=1)
    hour_angle = 2 * np.pi * forecast_time.hour / 24
    month_angle = 2 * np.pi * (forecast_time.month - 1) / 12

    features["hour"] = pd.Series(forecast_time.hour, index=forecast_time)
    features["day_of_week"] = pd.Series(forecast_time.dayofweek, index=forecast_time)
    features["month"] = pd.Series(forecast_time.month, index=forecast_time)
    features["is_weekend"] = pd.Series(
        (forecast_time.dayofweek >= 5).astype("int8"), index=forecast_time
    )
    features["hour_sin"] = pd.Series(np.sin(hour_angle), index=forecast_time)
    features["hour_cos"] = pd.Series(np.cos(hour_angle), index=forecast_time)
    features["month_sin"] = pd.Series(np.sin(month_angle), index=forecast_time)
    features["month_cos"] = pd.Series(np.cos(month_angle), index=forecast_time)

    result = pd.DataFrame(features, index=frame.index)
    result.index.name = "forecast_origin"
    result[TARGET_NAME] = target.shift(-1)
    return result
