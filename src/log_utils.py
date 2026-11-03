from __future__ import annotations

from datetime import date
from pathlib import Path
import os

import pandas as pd
from openpyxl import load_workbook

COLS = ["ID", "Ngày", "Người chạy", "Mô hình", "Bộ đặc trưng", "Cách chia dữ liệu",
        "Tham số", "Tập đánh giá", "RMSE", "MAE", "R²", "Thời gian chạy (s)", "Nhận xét"]
VALID_EVAL = {"CV-Train", "Train", "Test"}


def _next_row(ws) -> int:
    # Append after the last recorded ID. The workbook may contain formatted
    # blank rows, so stopping at the first gap can put newer IDs before older ones.
    populated = [
        row
        for row in range(2, ws.max_row + 1)
        if ws.cell(row=row, column=1).value not in (None, "")
    ]
    return max(populated, default=1) + 1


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
    # Save beside the workbook, then replace it in one operation. This avoids
    # leaving the shared log truncated if OneDrive briefly locks the target.
    temp_path = path.with_name(f"{path.stem}.{exp_id}.tmp{path.suffix}")
    try:
        wb.save(temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return exp_id


def read_log(path) -> pd.DataFrame:
    """Doc cac dong da ghi (bo dong vi du EXP-000) thanh DataFrame, de kiem tra trung / doi chieu so lieu."""
    ws = load_workbook(path, data_only=True)["Experiment_Log"]
    rows = [[c.value for c in row[:len(COLS)]] for row in ws.iter_rows(min_row=2)]
    df = pd.DataFrame(rows, columns=COLS)
    df = df[df["ID"].notna() & (df["ID"] != "")]
    return df[df["ID"] != "EXP-000"].reset_index(drop=True)  # EXP-000 = dong vi du


def validate_log(path) -> pd.DataFrame:
    """Kiem tra log truoc khi hop nhat. In canh bao, tra ve bang cac dong co van de."""
    df = read_log(path)
    issues = []
    def add(i, msg): issues.append({"ID": df.loc[i, "ID"], "Van de": msg})
    ids = df["ID"].tolist()
    for i, v in enumerate(ids):
        if ids.count(v) > 1: add(i, "ID trung")
    nums = [int(x.split("-")[1]) for x in ids if str(x).startswith("EXP-")]
    if nums != sorted(nums) or (nums and nums != list(range(nums[0], nums[0] + len(nums)))):
        issues.append({"ID": "-", "Van de": "ID khong lien tuc/khong tang dan"})
    key = ["Mô hình", "Bộ đặc trưng", "Tham số", "Tập đánh giá", "RMSE", "MAE", "R²"]
    for i in df[df.duplicated(key, keep="first")].index: add(i, "Trung noi dung voi dong truoc (chay lai bi ghi 2 lan?)")
    for i, r in df.iterrows():
        if r["Tập đánh giá"] not in VALID_EVAL: add(i, f"Tap danh gia sai: {r['Tập đánh giá']}")
        if any(pd.isna(r[c]) for c in ["RMSE", "MAE", "R²", "Người chạy", "Mô hình", "Tham số"]): add(i, "Thieu o bat buoc")
        if "random_state" not in str(r["Tham số"]) and not str(r["Mô hình"]).startswith("Naive"):
            add(i, "Tham so thieu random_state=42")
        if "TODO" in str(r["Nhận xét"]) or not str(r["Nhận xét"]).strip(): add(i, "Nhan xet con TODO/trong")
        if pd.notna(r["RMSE"]) and pd.notna(r["MAE"]) and r["MAE"] > r["RMSE"]: add(i, "MAE > RMSE (vo ly)")
    test = df[df["Tập đánh giá"] == "Test"]
    for m, g in test.groupby("Mô hình"):
        if len(g) > 1: issues.append({"ID": ", ".join(g["ID"]), "Van de": f"{m}: Test chay {len(g)} lan (chi duoc 1 lan)"})
    out = pd.DataFrame(issues, columns=["ID", "Van de"])
    print("Log OK" if out.empty else f"Co {len(out)} van de:"); 
    return out
