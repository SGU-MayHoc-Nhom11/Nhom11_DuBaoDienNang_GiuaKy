# Nhóm 11 – Dự báo công suất tiêu thụ điện năng hộ gia đình 

Bài toán: hồi quy chuỗi thời gian có giám sát, dự báo `Global_active_power` (kW) trung bình của giờ t+1.

## 1. Nguồn dữ liệu
- Individual Household Electric Power Consumption – Hebrail & Bérard (2012), UCI Machine Learning Repository
- DOI: 10.24432/C58K54 – Giấy phép: CC BY 4.0
- Ngày tải: 30/10/2026
- Tệp gốc lưu trong `data/raw/`: `individual+household+electric+power+consumption.zip` (19,68 MB). Giải nén ra `household_power_consumption.txt` (126,80 MB, không đưa lên GitHub vì vượt giới hạn dung lượng).
- Mã SHA-256 để kiểm chứng đúng tệp gốc:
  - zip: `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`
  - txt: `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7`
- Quy mô: 2.075.259 dòng, 9 cột, đo mỗi phút từ 16/12/2006 17:24 đến 26/11/2010 21:02 (thông tin chi tiết: `data/raw_data_info.md`).

## 2. Quy ước chung
- Chia dữ liệu: Train 12/2006–11/2009, Test 12/2009–11/2010; chọn mô hình bằng TimeSeriesSplit (5 fold) trong Train.
- Baseline: Naive (t-1), Naive (t-24), Linear Regression. Mô hình: Linear Regression, Random Forest, XGBoost.
- Độ đo: RMSE (chọn cấu hình), MAE, R². Seed: `random_state=42`.
- Test chỉ chạy **một lần** cho cấu hình đã chốt.

## 3. Cài đặt và chạy
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Giải nén dữ liệu gốc (chỉ cần làm một lần), đặt tệp .txt cùng thư mục với tệp zip:
```bash
cd data/raw
unzip "individual+household+electric+power+consumption.zip"   # tạo household_power_consumption.txt
shasum -a 256 household_power_consumption.txt                 # phải khớp mã SHA-256 ở mục 1 (Windows: certutil -hashfile ... SHA256)
cd ../..
```
Sau đó chạy lần lượt các notebook trong `notebooks/`, từ thư mục gốc của dự án:

| Bước | Notebook | Kết quả |
|---|---|---|
| 1 | `01_cleaning.ipynb` | `data/processed/hourly_clean.csv` (34.588 giờ), bảng kiểm soát chất lượng, hình `01_*` |
| 2 | `02_eda.ipynb` | Bảng `data/eda_*.csv`, nhận xét `data/eda_nhan_xet.md`, hình `02_*` |
| 3 | `03_features.ipynb` | `data/processed/features.csv` |
| 4 | `04_baseline.ipynb` | Kết quả baseline trên CV-Train, ghi vào `logs/experiment_log.xlsx` |
| 5 | `05_models` | Random Forest, XGBoost, đánh giá Test một lần |

Seed cố định `random_state=42` ở mọi bước có yếu tố ngẫu nhiên. `src/00_raw_info.py` tạo `data/raw_data_info.md` (số dòng, số cột, giá trị thiếu, SHA-256).

## 4. Cấu trúc thư mục
```
data/raw/        file gốc (không sửa)
data/processed/  hourly_clean.csv, features.csv
notebooks/       01_cleaning, 02_eda, 03_features, 04_baseline, 05_models
src/             00_raw_info.py, features.py, evaluate.py, split.py, log_utils.py (và mã mô hình của Nhung)
figures/         hình gốc .png/.svg
logs/            experiment_log.xlsx
models/          *.joblib
report/, slides/
```

## 5. Nguồn hỗ trợ
_(Linh điền ở Ngày 7: công cụ AI, tài liệu tham khảo đã dùng)_

## 6. Thành viên
Cao Ngọc Hân – Nguyễn An Nhung – Trần Đỗ Khánh Linh
