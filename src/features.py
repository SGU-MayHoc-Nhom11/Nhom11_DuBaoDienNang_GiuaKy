# Tác giả: An Nhung (Nhung)
# Ngày tạo: 30/10/2026 (commit 41f81b0)
# Mục đích: Tạo 26 đặc trưng và nhãn t+1 cho bài toán dự báo công suất giờ kế tiếp
#           (lag 1/24/168 giờ, rolling 3/24/168 giờ, 6 phép đo tại t, lịch của t+1, cờ thiếu/điền),
#           và kiểm tra không rò rỉ tương lai bằng assert_no_future_leakage().
#           Được gọi từ notebooks/dac_trung_notebooks/03_features.ipynb; đầu ra data/processed/features.csv.
# Lịch sử sửa:
# - 30/10/2026 (41f81b0): bản nháp đầu – make_supervised_features(), lag, rolling, lịch
# - 31/10/2026 (ded5aad): tách lại phần dựng đặc trưng, thêm assert_no_future_leakage()
# - 01/11/2026 (90738fc): dùng các cột *_ffill cho phép đo, thêm cờ is_filled, ffill_is_missing
# - 05/11/2026 (615eee2): thêm chú thích tiếng Việt cho từng nhóm đặc trưng
# - 16/11/2026: thêm phần đầu file (tác giả, ngày tạo, mục đích, lịch sử sửa); không sửa code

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
trạng thái. ``is_filled`` cho biết phép đo tại ``t`` đã được điền tiến;
``ffill_is_missing`` được tạo từ ``Global_active_power_ffill.isna()`` trước
khi điền trung vị để đánh dấu trạng thái còn thiếu. Hai cờ này cùng phân biệt
số đo thật, số đo đã điền tiến và số đo còn thiếu.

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
MEASUREMENT_COLUMNS = (
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
)
FFILL_COLUMNS = {name: f"{name}_ffill" for name in MEASUREMENT_COLUMNS}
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
    required = {TARGET_COLUMN, "is_filled", *FFILL_COLUMNS.values()}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required hourly columns: {missing}")

    # The shared missingness flag is valid only if all seven forward-filled
    # measurement columns have the same remaining-NaN pattern.
    shared_missing = pd.to_numeric(
        frame[FFILL_COLUMNS[TARGET_COLUMN]], errors="coerce"
    ).isna()
    for column, ffill_column in FFILL_COLUMNS.items():
        column_missing = pd.to_numeric(frame[ffill_column], errors="coerce").isna()
        if not column_missing.equals(shared_missing):
            raise ValueError(
                "Forward-filled measurement columns must share one missingness "
                f"pattern; {ffill_column} differs."
            )
    return frame


def make_supervised_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Build one-hour-ahead target lags, rolling summaries, and calendar fields.

    Rows are indexed by the forecast origin hour t. ``target_t_plus_1`` is
    the observed hourly mean at t + 1. The one-hour lag is the observation
    at t; the 24-hour and 168-hour lags are observations at t - 24 and
    t - 168. Rolling features end at t, and calendar features describe t + 1.

    Missing feature values at the start of the series and around missing
    measurements are intentionally left as NaN for the later preprocessing
    stage. The label is taken from the raw target and is never filled.
    """
    frame = _with_hourly_datetime_index(hourly)
    target = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    power_ffill = pd.to_numeric(frame[FFILL_COLUMNS[TARGET_COLUMN]], errors="coerce")
    is_filled = pd.to_numeric(frame["is_filled"], errors="coerce")
    if is_filled.isna().any() or not is_filled.isin((0, 1)).all():
        raise ValueError("is_filled must contain only non-missing binary values 0 or 1.")
    ffill_is_missing = power_ffill.isna()
    if (is_filled.eq(1) & ffill_is_missing).any():
        raise ValueError("A value cannot be both forward-filled and still missing.")

    features: dict[str, pd.Series] = {}

    # The 1-hour lag is the forward-filled measurement at t; 24h and 168h
    # lags are the corresponding values at t-24 and t-168.
    lag_shifts = {1: 0, 24: 24, 168: 168}
    for lag in LAG_HOURS:
        features[f"power_lag_{lag}h"] = power_ffill.shift(lag_shifts[lag])

    # Add the other six measurements at t. Global_active_power at t is already
    # represented by power_lag_1h, so it is not duplicated.
    for column in MEASUREMENT_COLUMNS:
        if column == TARGET_COLUMN:
            continue
        features[f"{column}_at_t"] = pd.to_numeric(
            frame[FFILL_COLUMNS[column]], errors="coerce"
        )

    # These flags describe the input hour t. The missing-after-ffill flag must
    # be created before the later fold-local median imputation.
    features["is_filled"] = is_filled.astype("int8")
    features["ffill_is_missing"] = ffill_is_missing.astype("int8")

    # Optional coverage feature for partial hours, if supplied by Hân.
    if "n_valid_min" in frame.columns:
        features["n_valid_min_at_t"] = pd.to_numeric(
            frame["n_valid_min"], errors="coerce"
        )

    # The row is indexed by t, so each trailing window ends at t.
    for window in ROLLING_HOURS:
        rolling = power_ffill.rolling(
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
    from the forward-filled hourly inputs, checks that current-hour values and
    missingness flags are aligned to t, checks that calendar values describe
    t+1, and checks that the label is the unfilled target shifted to t+1. It
    also rejects undeclared columns, which could silently carry future data.
    Call this after ``make_supervised_features`` while developing the feature
    pipeline. These assertions verify temporal construction; train/test
    splitting and fold-local imputation/scaling are checked in the modeling
    pipeline.
    """
    frame = _with_hourly_datetime_index(hourly)
    target = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    power_ffill = pd.to_numeric(frame[FFILL_COLUMNS[TARGET_COLUMN]], errors="coerce")
    is_filled = pd.to_numeric(frame["is_filled"], errors="coerce")
    expected_index = frame.index

    assert supervised.index.equals(expected_index), (
        "Feature rows must be indexed by their forecast origin hour t."
    )

    expected_columns = {
        *(f"power_lag_{lag}h" for lag in LAG_HOURS),
        *(
            f"{column}_at_t"
            for column in MEASUREMENT_COLUMNS
            if column != TARGET_COLUMN
        ),
        *(
            name
            for window in ROLLING_HOURS
            for name in (
                f"power_rolling_mean_{window}h",
                f"power_rolling_std_{window}h",
            )
        ),
        "is_filled",
        "ffill_is_missing",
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
    if "n_valid_min" in frame.columns:
        expected_columns.add("n_valid_min_at_t")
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
    # Lag 1h là giá trị tại t; lag 24h, 168h là giá trị tại t-24, t-168
    lag_shifts = {1: 0, 24: 24, 168: 168}
    for lag in LAG_HOURS:
        assert_same_values(
            f"power_lag_{lag}h", power_ffill.shift(lag_shifts[lag])
        )
    # Sáu phép đo còn lại tại t (P(t) đã có trong power_lag_1h)
    for column in MEASUREMENT_COLUMNS:
        if column == TARGET_COLUMN:
            continue
        assert_same_values(
            f"{column}_at_t",
            pd.to_numeric(frame[FFILL_COLUMNS[column]], errors="coerce"),
        )
    # Cờ trạng thái tại t, tạo TRƯỚC bước điền trung vị
    assert_same_values("is_filled", is_filled.astype("int8"))
    assert_same_values("ffill_is_missing", power_ffill.isna().astype("int8"))
    if "n_valid_min" in frame.columns:
        assert_same_values(
            "n_valid_min_at_t",
            pd.to_numeric(frame["n_valid_min"], errors="coerce"),
        )
    # Dòng có chỉ số t nên mỗi cửa sổ kết thúc tại t
    for window in ROLLING_HOURS:
        rolling = power_ffill.rolling(window=window, min_periods=window)
        assert_same_values(f"power_rolling_mean_{window}h", rolling.mean())
        assert_same_values(f"power_rolling_std_{window}h", rolling.std())
    # Lịch mô tả giờ t+1 (đã biết trước), gắn vào dòng t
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
