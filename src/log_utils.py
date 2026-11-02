"""Ghi 1 lan chay vao logs/experiment_log.xlsx (Nhom 11).

Dung: log_run(path, id=..., nguoi='Linh', mo_hinh='Linear Regression', ...)
Tu dong tim dong trong dau tien (tu dong 3) va giu nguyen dinh dang san co.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

COLS = ["ID", "Ngày", "Người chạy", "Mô hình", "Bộ đặc trưng", "Cách chia dữ liệu",
        "Tham số", "Tập đánh giá", "RMSE", "MAE", "R²", "Thời gian chạy (s)", "Nhận xét"]
VALID_EVAL = {"CV-Train", "Train", "Test"}


def _next_row(ws) -> int:
    r = 3  # dong 1 = header, dong 2 = vi du EXP-000
    while ws.cell(row=r, column=1).value not in (None, ""):
        r += 1
    return r


def next_id(path) -> str:
    ws = load_workbook(path)["Experiment_Log"]
    n = 0
    for r in range(2, ws.max_row + 1):
        v = ws.cell(row=r, column=1).value
        if isinstance(v, str) and v.startswith("EXP-"):
            n = max(n, int(v.split("-")[1]))
    return f"EXP-{n + 1:03d}"


def log_run(path, *, nguoi, mo_hinh, bo_dac_trung, cach_chia, tham_so,
            tap_danh_gia, rmse, mae, r2, thoi_gian_s=None, nhan_xet="", ngay=None):
    if tap_danh_gia not in VALID_EVAL:
        raise ValueError(f"Tap danh gia phai thuoc {VALID_EVAL}")
    path = Path(path)
    wb = load_workbook(path)
    ws = wb["Experiment_Log"]
    r = _next_row(ws)
    exp_id = next_id(path)
    vals = [exp_id, ngay or date.today(), nguoi, mo_hinh, bo_dac_trung, cach_chia,
            str(tham_so), tap_danh_gia, rmse, mae, r2, thoi_gian_s, nhan_xet]
    for c, v in enumerate(vals, 1):
        ws.cell(row=r, column=c, value=v)
    wb.save(path)
    return exp_id


def read_log(path) -> pd.DataFrame:
    """Doc cac dong da ghi (bo dong vi du EXP-000) thanh DataFrame, de kiem tra trung / doi chieu so lieu."""
    ws = load_workbook(path, data_only=True)["Experiment_Log"]
    rows = [[c.value for c in row[:len(COLS)]] for row in ws.iter_rows(min_row=3)]
    df = pd.DataFrame(rows, columns=COLS)
    return df[df["ID"].notna() & (df["ID"] != "")].reset_index(drop=True)
