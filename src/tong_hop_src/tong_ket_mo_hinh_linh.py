"""
Gom kết quả từng mô hình thành bảng tổng kết trong tong_ket_mo_hinh/.
Số liệu chỉ đọc từ logs/experiment_log.xlsx (sheet Experiment_Log), không tính lại,
không huấn luyện, không đọc hay chấm lại tập Test.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs" / "experiment_log.xlsx"
OUT = ROOT / "tong_ket_mo_hinh"

# EXP-007–010 là lượt chạy cũ ngày 02/11 (EXP-010 dùng Test cũ 8.368 mẫu), không đưa vào bảng chính.
LOAI = {"EXP-007", "EXP-008", "EXP-009", "EXP-010"}
TEN_CHUAN = {
    "Naive t-1": "Naive t-1",
    "Naive t-24": "Naive t-24",
    "Linear Regression": "Linear Regression",
    "Random Forest mặc định": "Random Forest mặc định",
    "XGBoost mặc định": "XGBoost mặc định",
    "XGBoost tối ưu": "XGBoost tối ưu",
}


def main() -> None:
    log = pd.read_excel(LOG, sheet_name="Experiment_Log")
    log = log[~log["ID"].isin(LOAI)].copy()
    log["Mô hình"] = log["Mô hình"].map(lambda x: TEN_CHUAN.get(str(x), str(x)))
    cot = ["Mô hình", "Tập đánh giá", "ID", "Ngày", "Người chạy", "RMSE", "MAE", "R²", "Thời gian chạy (s)"]
    dai = log[cot].sort_values(["Mô hình", "Tập đánh giá"]).reset_index(drop=True)
    OUT.mkdir(exist_ok=True)
    dai.to_csv(OUT / "ket_qua_theo_mo_hinh_dai.csv", index=False, encoding="utf-8-sig")

    rong = dai.pivot_table(index="Mô hình", columns="Tập đánh giá", values=["RMSE", "MAE", "R²"], aggfunc="first")
    rong.columns = [f"{chi_so} {tap}" for chi_so, tap in rong.columns]
    rong["Nguồn (ID)"] = dai.groupby("Mô hình")["ID"].apply(lambda s: ", ".join(s))
    rong.to_csv(OUT / "ket_qua_theo_mo_hinh_rong.csv", encoding="utf-8-sig")
    print(f"Đã ghi {len(dai)} dòng vào {OUT.relative_to(ROOT)} (nguồn {LOG.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
