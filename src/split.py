"""Chia du lieu theo thoi gian (khong xao tron) cho Nhom 11.

Train: 12/2006 - 11/2009
Test : 12/2009 - 11/2010
Chon/tinh chinh mo hinh bang TimeSeriesSplit TRONG Train; Test chi chay 1 lan.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

TRAIN_START = "2006-12-01 00:00:00"
TRAIN_END = "2009-11-30 23:59:59"
TEST_START = "2009-12-01 00:00:00"
TEST_END = "2010-11-30 23:59:59"
N_SPLITS = 5  # TimeSeriesSplit 5 fold
TIME_COL = "forecast_origin"   # cot thoi gian trong features.csv (gio t)
TARGET = "target_t_plus_1"     # nhan = cong suat gio t+1 (chua dien)
WARMUP_ROWS = 168              # dong dau chuoi thieu lag/rolling 168h
NAIVE_COLS = ["naive_t1", "naive_t24"]  # cot phu tro, KHONG phai dac trung


def time_split(df: pd.DataFrame, time_col: str | None = None):
    """Tra ve (train, test). `df` co DatetimeIndex, hoac chi dinh `time_col`."""
    d = df.copy()
    if time_col is not None:
        d[time_col] = pd.to_datetime(d[time_col])
        d = d.set_index(time_col)
    if not isinstance(d.index, pd.DatetimeIndex):
        raise TypeError("Can DatetimeIndex hoac truyen time_col")
    d = d.sort_index()

    train = d.loc[TRAIN_START:TRAIN_END]
    test = d.loc[TEST_START:TEST_END]
    check_no_overlap(train, test)
    return train, test


def check_no_overlap(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Assert: Train ket thuc truoc khi Test bat dau, khong trung moc thoi gian."""
    assert len(train) > 0 and len(test) > 0, "Train/Test rong"
    assert train.index.max() < test.index.min(), (
        f"Chong lan thoi gian: train max={train.index.max()} >= test min={test.index.min()}"
    )
    assert train.index.intersection(test.index).empty, "Train va Test trung moc thoi gian"


def split_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Bang so mau + khoang thoi gian tung tap (dua vao bao cao)."""
    n = len(train) + len(test)
    rows = []
    for name, d in [("Train", train), ("Test", test)]:
        rows.append({
            "Tap": name,
            "So mau": len(d),
            "Ty le (%)": round(100 * len(d) / n, 2),
            "Bat dau": d.index.min(),
            "Ket thuc": d.index.max(),
        })
    return pd.DataFrame(rows)


def get_cv(n_splits: int = N_SPLITS) -> TimeSeriesSplit:
    """TimeSeriesSplit dung chung cho moi nguoi (chi dung tren Train)."""
    return TimeSeriesSplit(n_splits=n_splits)


def load_model_data(path, drop_naive_na: bool = True) -> pd.DataFrame:
    """Doc features.csv va ap QUY TAC LOC DONG DUNG CHUNG cho MOI mo hinh (baseline, RF, XGBoost).

    Quy tac (de so sanh cong bang, cung tap dong cho moi mo hinh):
      1. Bo 168 dong dau chuoi (khong du lich su lag/rolling 168h).
      2. Bo dong co nhan t+1 bi thieu (nhan khong duoc dien).
      3. Neu drop_naive_na=True: bo dong khong tinh duoc Naive t-1 / t-24
         (de baseline va mo hinh duoc cham tren CUNG tap dong).
    Cot Naive duoc tao TRUOC khi bo dong (dich theo thoi gian, freq='h'), chi dung du lieu qua khu.
    Tra ve DataFrame co DatetimeIndex; cot dac trung = moi cot khac TARGET va NAIVE_COLS.
    """
    df = pd.read_csv(Path(path), parse_dates=[TIME_COL]).set_index(TIME_COL).sort_index()
    assert df.index.is_unique, "Co moc thoi gian trung"
    # nhan cua dong t la P(t+1) => P(t) = nhan cua dong t-1 ; P(t-23) = nhan cua dong t-24
    df["naive_t1"] = df[TARGET].shift(1, freq="h").reindex(df.index)
    df["naive_t24"] = df[TARGET].shift(24, freq="h").reindex(df.index)
    df = df.iloc[WARMUP_ROWS:]
    keep = df[TARGET].notna()
    if drop_naive_na:
        keep &= df[NAIVE_COLS].notna().all(axis=1)
    return df[keep]


def feature_columns(df: pd.DataFrame) -> list:
    """Danh sach cot dac trung (loai nhan va cot Naive)."""
    return [c for c in df.columns if c not in [TARGET] + NAIVE_COLS]
