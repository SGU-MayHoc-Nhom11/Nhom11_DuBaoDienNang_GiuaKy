"""Tạo đặc trưng để dự báo trước một giờ công suất điện hộ gia đình.

Quy ước dữ liệu đầu vào
-----------------------
``hourly`` có một dòng cho mỗi giờ theo thứ tự thời gian và được đánh chỉ số
bằng giờ quan sát gần nhất ``t``. Với dòng có chỉ số ``t``, các đặc trưng lấy
từ phép đo chỉ sử dụng dữ liệu đến hết giờ ``t``; nhãn là giá trị mục tiêu ở
giờ ``t + 1``. Đặc trưng lịch được tạo cho giờ ``t + 1`` vì thông tin lịch
của giờ đó đã biết trước.

Lý do chọn đặc trưng
-------------------
Các giá trị công suất trễ biểu diễn tính liên tục của chuỗi và những quy luật
tiêu thụ lặp lại theo ngày hoặc tuần. Trung bình trượt và độ lệch chuẩn trượt
tóm tắt mức tiêu thụ gần đây và độ biến động, chỉ dùng dữ liệu đến thời điểm
dự báo. Các trường lịch có thể biết trước cho giờ cần dự báo. Cặp sin/cos biểu
diễn liên tục chu kỳ trong ngày và chu kỳ trong năm; chẳng hạn 23 giờ gần với
0 giờ. Cuối tuần được biểu diễn bằng cờ nhị phân vì đây là phân biệt giữa hai
trạng thái. Cờ báo giá trị thiếu, nếu được tạo ở bước tiền xử lý sau này, cũng
nên là nhị phân để mô hình nhận biết giá trị nào đã được điền thay cho quan
sát bị thiếu.

Không dùng mã hóa one-hot trong bộ tạo đặc trưng này: hai biến tuần hoàn chính
được biểu diễn gọn bằng các cặp sin/cos, cuối tuần vốn đã là biến nhị phân,
còn thứ trong tuần được giữ dưới dạng số để hạn chế số lượng cột. Cách biểu
diễn thứ bằng số phù hợp tự nhiên hơn với mô hình cây; với mô hình tuyến tính,
nó hàm ý thứ tự và khoảng cách giữa các ngày, vì vậy cần lưu ý hạn chế này khi
diễn giải hệ số. Nếu cần nghiên cứu riêng ảnh hưởng của từng ngày trong tuần,
cách mã hóa phải được quyết định bằng các fold thuộc tập Train, tuyệt đối
không dựa vào tập Test.

Mô-đun này chỉ tạo đặc trưng và nhãn. Mô-đun không điền giá trị thiếu, chuẩn
hóa đặc trưng, huấn luyện mô hình hay lựa chọn mô hình. Giá trị mục tiêu bị
thiếu được giữ nguyên và không được điền.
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

    # Calendar values are indexed by forecast origin t, although their values
    # describe t+1. This avoids pandas aligning on the shifted forecast_time
    # index and filling the calendar columns with NaN.
    features["hour"] = pd.Series(forecast_time.hour, index=frame.index)
    features["day_of_week"] = pd.Series(forecast_time.dayofweek, index=frame.index)
    features["month"] = pd.Series(forecast_time.month, index=frame.index)
    features["is_weekend"] = pd.Series(
        (forecast_time.dayofweek >= 5).astype("int8"), index=frame.index
    )
    features["hour_sin"] = pd.Series(np.sin(hour_angle), index=frame.index)
    features["hour_cos"] = pd.Series(np.cos(hour_angle), index=frame.index)
    features["month_sin"] = pd.Series(np.sin(month_angle), index=frame.index)
    features["month_cos"] = pd.Series(np.cos(month_angle), index=frame.index)

    result = pd.DataFrame(features, index=frame.index)
    result.index.name = "forecast_origin"
    result[TARGET_NAME] = target.shift(-1)
    return result


def assert_no_future_leakage(
    hourly: pd.DataFrame,
    supervised: pd.DataFrame,
) -> None:
    """Assert that measurement-based inputs at t use no measurements after t.

    The check independently rebuilds every expected lag and trailing window
    from the hourly target, checks that calendar values describe t+1, and
    checks that the only label is the target shifted to t+1. It also rejects
    undeclared columns, which could otherwise silently carry future data.
    Call this after ``make_supervised_features`` while developing the feature
    pipeline. These assertions verify temporal construction; train/test
    splitting and fold-local imputation/scaling are checked in the modeling
    pipeline.
    """
    frame = _with_hourly_datetime_index(hourly)
    target = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    expected_index = frame.index

    assert supervised.index.equals(expected_index), (
        "Feature rows must be indexed by their forecast origin hour t."
    )

    expected_columns = {
        *(f"power_lag_{lag}h" for lag in LAG_HOURS),
        *(
            name
            for window in ROLLING_HOURS
            for name in (
                f"power_rolling_mean_{window}h",
                f"power_rolling_std_{window}h",
            )
        ),
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        TARGET_NAME,
    }
    assert set(supervised.columns) == expected_columns, (
        "Unexpected/missing columns: review them for accidental future inputs."
    )

    def assert_same_values(column: str, expected: pd.Series) -> None:
        actual_values = pd.to_numeric(supervised[column], errors="coerce").to_numpy()
        expected_values = pd.to_numeric(expected, errors="coerce").to_numpy()
        np.testing.assert_allclose(
            actual_values,
            expected_values,
            equal_nan=True,
            err_msg=f"Unexpected temporal alignment in {column}.",
        )

    lag_shifts = {1: 0, 24: 24, 168: 168}
    for lag in LAG_HOURS:
        assert_same_values(f"power_lag_{lag}h", target.shift(lag_shifts[lag]))

    for window in ROLLING_HOURS:
        rolling = target.rolling(window=window, min_periods=window)
        assert_same_values(f"power_rolling_mean_{window}h", rolling.mean())
        assert_same_values(f"power_rolling_std_{window}h", rolling.std())

    forecast_time = expected_index + pd.Timedelta(hours=1)
    calendar_values = {
        "hour": forecast_time.hour,
        "day_of_week": forecast_time.dayofweek,
        "month": forecast_time.month,
        "is_weekend": (forecast_time.dayofweek >= 5).astype("int8"),
        "hour_sin": np.sin(2 * np.pi * forecast_time.hour / 24),
        "hour_cos": np.cos(2 * np.pi * forecast_time.hour / 24),
        "month_sin": np.sin(2 * np.pi * (forecast_time.month - 1) / 12),
        "month_cos": np.cos(2 * np.pi * (forecast_time.month - 1) / 12),
    }
    for column, values in calendar_values.items():
        expected = pd.Series(values, index=expected_index)
        assert_same_values(column, expected)

    assert_same_values(TARGET_NAME, target.shift(-1))
