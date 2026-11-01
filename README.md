# Nhóm 11 – Dự báo công suất tiêu thụ điện năng hộ gia đình (Giữa kỳ Máy học)

Bài toán: hồi quy chuỗi thời gian có giám sát, dự báo `Global_active_power` (kW) trung bình của giờ t+1.

## 1. Nguồn dữ liệu
- Individual Household Electric Power Consumption – Hebrail & Bérard (2012), UCI Machine Learning Repository
- DOI: 10.24432/C58K54 – Giấy phép: CC BY 4.0
- Ngày tải: _(Hân điền)_ – Mã SHA-256: _(Hân điền)_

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
Chạy lần lượt notebooks/01_cleaning → 05_models.

## 4. Cấu trúc thư mục
```
data/raw/        file gốc (không sửa)
data/processed/  hourly_clean.csv, features.csv
notebooks/       01_cleaning, 02_eda, 03_features, 04_baseline, 05_models
src/             features.py, evaluate.py, split.py
figures/         hình gốc .png/.svg
logs/            experiment_log.xlsx
models/          *.joblib
report/, slides/
```

## 5. Nguồn hỗ trợ
_(Linh điền ở Ngày 7: công cụ AI, tài liệu tham khảo đã dùng)_

## 6. Thành viên
Cao Ngọc Hân – Nguyễn An Nhung – Trần Đỗ Khánh Linh
