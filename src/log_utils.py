from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import json
import os
import platform
import subprocess
import sys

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


# ---------------------------------------------------------------------------
# L25 (Linh, 17/11/2026) - luu_lan_chay(): luu moi lan chay vao mot thu muc rieng
# thi_nghiem/<buoc>_thi_nghiem/<ma>_<ten>_<YYMMDD-HHMM>/
# ---------------------------------------------------------------------------
_METRICS_LIB = ("numpy", "pandas", "scikit-learn", "xgboost", "matplotlib", "scipy", "joblib", "openpyxl", "wandb")


def _phien_ban_thu_vien() -> dict:
    from importlib import metadata
    out = {"python": platform.python_version()}
    for name in _METRICS_LIB:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass  # thu vien khong cai thi khong ghi
    return out


def _git_commit(root: Path):
    try:
        res = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return res.stdout.strip() or None
    except Exception:
        return None


def _tom_tat_fold(ket_qua_fold: pd.DataFrame) -> dict:
    """Trung binh va do lech chuan (ddof=1) cua tung cot so, theo cot 'tap' (Train/Valid) neu co."""
    df = ket_qua_fold
    bo = {"fold", "n_fit", "n_val", "n_train", "n_valid", "n"}
    cot_so = [c for c in df.columns if c not in bo and pd.api.types.is_numeric_dtype(df[c])]

    def mot_nhom(g: pd.DataFrame) -> dict:
        return {c: {"trung_binh": float(g[c].mean()),
                    "do_lech_chuan": float(g[c].std(ddof=1)) if len(g) > 1 else None}
                for c in cot_so} | {"so_fold": int(len(g))}

    if "tap" in df.columns:
        return {str(k): mot_nhom(g) for k, g in df.groupby("tap", sort=False)}
    return mot_nhom(df)


def luu_lan_chay(buoc: str, ma: str, ten: str, *, nguoi: str, root=None,
                 tham_so: dict | None = None, seed: int = 42,
                 cach_chia: str | None = None, bo_dac_trung=None,
                 file_log=None, ket_qua_fold: pd.DataFrame | None = None,
                 tom_tat: dict | None = None, thoi_diem: datetime | None = None) -> Path:
    """Tao thi_nghiem/<buoc>_thi_nghiem/<ma>_<ten>_<YYMMDD-HHMM>/ va ghi:

    - config.json: tham so, seed, cach chia, bo dac trung, phien ban thu vien, duong dan log, ma commit hien tai.
    - ket_qua_fold.csv -> ket_qua_tung_fold.csv: RMSE, MAE, R2 tren Train va Valid moi fold.
      Chi ghi khi truyen ket_qua_fold; KHONG truyen (ket_qua_fold=None) van goi duoc, khi do config.json
      ghi "co_ket_qua_fold": false va khong tao ket_qua_tung_fold.csv.
    - tom_tat.json: trung binh +- do lech chuan tinh tu ket_qua_fold (neu co); co the them/ghi de bang tom_tat={...}.

    buoc: ten buoc cua thu muc cha, vi du "baseline", "mo_hinh", "gom_cum"  -> thi_nghiem/baseline_thi_nghiem/.
    ket_qua_fold: DataFrame dang dai gom cot fold, tap ("Train"/"Valid"), RMSE, MAE, R2 (mot dong moi fold va moi tap);
    hoac dang rong, moi dong mot fold. Moi cot so khac fold, n_* deu duoc tom tat.
    Tra ve duong dan thu muc lan chay (Path)."""
    root = Path(root) if root is not None else next(
        p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src" / "split.py").is_file())
    thoi_diem = thoi_diem or datetime.now()
    goc = root / "thi_nghiem" / f"{buoc}_thi_nghiem"
    ten_thu_muc = f"{ma}_{ten}_{thoi_diem:%y%m%d-%H%M}"
    thu_muc, k = goc / ten_thu_muc, 1
    while thu_muc.exists():  # hai lan chay cung phut: them hau to -2, -3, ...
        k += 1
        thu_muc = goc / f"{ten_thu_muc}-{k}"
    thu_muc.mkdir(parents=True)

    duong_dan_log = None
    if file_log is not None:
        fl = Path(file_log)
        try:
            duong_dan_log = fl.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            duong_dan_log = str(fl)
    config = {"ma": ma, "ten": ten, "buoc": buoc, "nguoi_chay": nguoi,
              "thoi_diem": thoi_diem.isoformat(timespec="seconds"),
              "tham_so": tham_so or {}, "seed": seed, "cach_chia": cach_chia, "bo_dac_trung": bo_dac_trung,
              "phien_ban_thu_vien": _phien_ban_thu_vien(), "ma_commit": _git_commit(root),
              "duong_dan_log": duong_dan_log, "co_ket_qua_fold": ket_qua_fold is not None}
    with open(thu_muc / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2, default=str)

    ket_qua_tom_tat = {}
    if ket_qua_fold is not None:
        ket_qua_fold.to_csv(thu_muc / "ket_qua_tung_fold.csv", index=False, encoding="utf-8-sig")
        ket_qua_tom_tat = _tom_tat_fold(ket_qua_fold)
    if tom_tat:
        ket_qua_tom_tat = {**ket_qua_tom_tat, **tom_tat}
    with open(thu_muc / "tom_tat.json", "w", encoding="utf-8") as f:
        json.dump(ket_qua_tom_tat, f, ensure_ascii=False, indent=2, default=str)
    return thu_muc
