"""Đối chiếu EDA E0.4–E0.8 (RQ1, RQ2) sau khi chạy lại 01_cleaning.

Tác giả: Cao Ngọc Hân (Nhóm 11). Ngày tạo: 24/11/2026.

Cách làm:
- Tạo một git worktree TẠM từ nhánh main, chạy lại từ đầu 5 notebook 02_E0.4 → 02_E0.8 ở đó
  (W&B tắt, không ghi đè notebook trong repo chính), rồi xoá worktree.
- So từng byte 10 bảng data/eda_data/eda_rq1_*.csv, eda_rq2_*.csv sinh ra với bản đã commit trên main.
- Ghi log vào logs/eda_log/<ngày>_<giờphút>_02_E0.4-E0.8_doi_chieu_Han.log của repo đang chạy script.

Chạy từ thư mục gốc repo, trong môi trường tạo từ requirements.txt:
    python src/eda_src/doi_chieu_E04_E08_Han.py
Mất khoảng 1–2 phút.
"""
import datetime, hashlib, importlib.util, os, subprocess, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = [
    "notebooks/eda_notebooks/02_E0.4_phan_bo_cong_suat_theo_gio_Han.ipynb",
    "notebooks/eda_notebooks/02_E0.5_rq1_theo_gio_va_thu_Han.ipynb",
    "notebooks/eda_notebooks/02_E0.6_rq1_theo_thang_mua_xu_huong_Han.ipynb",
    "notebooks/eda_notebooks/02_E0.7_rq1_chu_ky_va_cong_to_phu_Han.ipynb",
    "notebooks/eda_notebooks/02_E0.8_rq2_tuong_quan_Han.ipynb",
]
BANG = [f"data/eda_data/eda_{t}.csv" for t in (
    "rq1_submeter_theo_gio", "rq1_theo_gio", "rq1_theo_nam", "rq1_theo_thang_chuoi", "rq1_theo_thang_mua",
    "rq1_theo_thu", "rq2_pearson", "rq2_spearman", "rq2_tuong_quan_tre", "rq2_voi_global_active_power")]


def sh(*lenh, cwd=REPO):
    r = subprocess.run(list(lenh), cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(lenh)}\n{r.stderr}")
    return r.stdout.strip()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    # dùng lại hàm chạy notebook không cần Jupyter của script H25
    spec = importlib.util.spec_from_file_location("h25", REPO / "src/tong_hop_src/kiem_tra_cheo_H25_Han.py")
    h25 = importlib.util.module_from_spec(spec); spec.loader.exec_module(h25)

    bat_dau = datetime.datetime.now()
    nguoi = subprocess.run(["git", "config", "user.name"], cwd=REPO, capture_output=True, text=True).stdout.strip() or "Han"
    ma_main = sh("git", "rev-parse", "--short", "main")
    dong = [f"Đối chiếu EDA RQ1, RQ2 – {bat_dau:%Y-%m-%d %H:%M:%S} – người chạy: {nguoi}",
            "Mục đích: kiểm tra 5 notebook E0.4–E0.8 chạy lại trên data/processed/hourly_clean.csv cho ra đúng các bảng đã commit.",
            f"Cách làm: chạy lại từng notebook E0.4–E0.8 trong worktree tạm từ main ({ma_main}), W&B tắt, "
            "không ghi đè notebook trong repo; so từng byte bảng sinh ra với bản đã commit trên main."]
    os.environ.pop("BAT_WANDB", None)
    wt = Path(tempfile.mkdtemp(prefix="doi_chieu_eda_")) / "wt"
    sh("git", "worktree", "add", "--detach", str(wt), "main")
    try:
        dong.append("hourly_clean.csv sha256: " + sha((wt / "data/processed/hourly_clean.csv").read_bytes()))
        dong.append("")
        for nb in NOTEBOOK:
            dem, loi = h25.chay_notebook(wt / nb)
            dong.append(f"{Path(nb).name}: {dem} ô code, {'lỗi ' + loi if loi else '0 ô lỗi'}")
        dong.append("")
        giong = 0
        for b in BANG:
            goc = subprocess.run(["git", "show", f"main:{b}"], cwd=REPO, capture_output=True).stdout
            moi = (wt / b).read_bytes() if (wt / b).exists() else b""
            ok = goc == moi and moi != b""
            giong += ok
            dong.append(f"{'GIỐNG' if ok else 'KHÁC '}  {b}  sha256 {sha(moi)[:16]}")
        dong.append("")
        dong.append(f"Kết luận: {giong}/{len(BANG)} bảng RQ1, RQ2 giống hệt bản đã commit.")
    finally:
        sh("git", "worktree", "remove", "--force", str(wt))
    ra = REPO / f"logs/eda_log/{bat_dau:%Y-%m-%d_%H%M}_02_E0.4-E0.8_doi_chieu_Han.log"
    ra.write_text("\n".join(dong) + "\n", encoding="utf-8")
    print("\n".join(dong))
    print(f"\nĐã ghi {ra.relative_to(REPO)}; đã xoá worktree tạm.")


if __name__ == "__main__":
    main()
