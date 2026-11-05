# Nhóm 11 – Dự báo công suất tiêu thụ điện năng hộ gia đình

Bài toán là hồi quy chuỗi thời gian có giám sát: dự báo `Global_active_power` trung bình của giờ kế tiếp, `t+1`, từ thông tin đã có đến hết giờ `t`.

## 1. Nguồn dữ liệu (Hân)

- Bộ dữ liệu: *Individual Household Electric Power Consumption* – Hebrail & Bérard (2012), UCI Machine Learning Repository.
- DOI: `10.24432/C58K54`.
- Giấy phép: CC BY 4.0.
- Link tải, ngày tải và SHA-256: **Hân bổ sung**.
- Đặt tệp gốc trong `data/raw/` rồi giải nén thành `household_power_consumption.txt`.

## 2. Mô hình và cách đánh giá (Nhung)

Đầu vào mô hình là 26 đặc trưng được tạo trong `notebooks/03_features.ipynb`. Các mô hình được so sánh trên cùng tập dòng: bỏ 168 dòng warm-up đầu chuỗi, nhãn thiếu và dòng không có dự báo Naive `t−1` hoặc `t−24`. Tập chung có 33.817 dòng; chia theo thời điểm của nhãn `t+1` thành 25.545 dòng Train và 8.272 dòng Test.

So sánh gồm hai baseline Naive (`t−1`, `t−24`), Linear Regression, Random Forest mặc định, XGBoost mặc định và XGBoost được tinh chỉnh. Mỗi pipeline điền giá trị đầu vào còn thiếu bằng trung vị được học trên phần Train của fold. Linear Regression còn dùng `StandardScaler`; mô hình cây không cần chuẩn hóa.

Chọn cấu hình bằng `TimeSeriesSplit` 5-fold bên trong Train. `GridSearchCV` thử 8 cấu hình XGBoost và xếp hạng theo RMSE CV-Train. Cấu hình đã chốt là `learning_rate=0.05`, `max_depth=6`, `n_estimators=100`. MAE và R² được báo cáo để diễn giải; Test chỉ đánh giá cấu hình đã chốt, không dùng để chọn mô hình.

## 3. Cài đặt và chạy lại

Chạy các lệnh từ thư mục gốc repo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Mở repo trong VS Code và chọn kernel `.venv` cho Jupyter. Chạy `notebooks/01_cleaning.ipynb` để tạo `data/processed/hourly_clean.csv`, sau đó chạy `notebooks/03_features.ipynb` để tạo `data/processed/features.csv`. `notebooks/02_eda.ipynb` chứa phân tích khám phá; `notebooks/04_baseline.ipynb` chứa phần baseline riêng. `notebooks/05_models.ipynb` chỉ đọc log nhóm `logs/experiment_log.xlsx` để trình bày kết quả; notebook không huấn luyện mô hình và không ghi vào workbook.

Để chạy một lượt so sánh mô hình mới, khi dữ liệu đặc trưng đã sẵn sàng và có workbook log riêng với các sheet `Experiment_Log` và `xgb_grid_candidates`, chạy:

```powershell
python -m src.run_model_comparison
```

Lệnh này chạy CV-Train, fit trên toàn Train rồi đánh giá Test một lần. Kết quả được ghi vào `logs/experiment_log_nhung_day5_test.xlsx` và `logs/day5_test_metrics.json`; các mô hình RF/XGBoost được lưu trong `models/`. Chỉ notebook 05 đọc log nhóm; không đổi đường dẫn ghi log trong script sang `logs/experiment_log.xlsx`. Script từ chối chạy nếu log riêng đã có kết quả Test của các mô hình trong lượt này.

Workbook log riêng là tệp cục bộ, không nằm trong repo; khi chạy trên bản clone mới, cần chuẩn bị workbook với đúng hai sheet nói trên trước. Lệnh này dành cho một lượt thực nghiệm mới, không phải để tái tạo lại Test đã báo cáo.

Để tạo bảng importance và hệ số Linear Regression từ các mô hình đã lưu, chạy:

```powershell
python -m src.day5_interpretation
```

Lệnh này tạo `data/processed/feature_importance_train_models.csv`, `data/processed/linear_regression_train_coefficients.csv` và các hình `figures/05_*.png`/`.svg`. Nó không đánh giá Test.

**Trạng thái kết quả hiện tại:** Test đã được chạy một lần; không chạy lại chỉ để xem bảng kết quả. Mở notebook 05 để đọc log nhóm; chạy các cell này chỉ đọc dữ liệu và không lưu thay đổi vào workbook.

## 4. Cấu trúc thư mục

```text
data/raw/        dữ liệu gốc
data/processed/  hourly_clean.csv, features.csv và bảng kết quả đặc trưng
notebooks/       quy trình làm sạch, EDA, tạo đặc trưng, baseline và kết quả mô hình
src/             tạo đặc trưng, chia dữ liệu, huấn luyện, đánh giá và diễn giải
figures/         hình kết quả .png/.svg
logs/            log riêng của Nhung và checkpoint Test
models/          các pipeline đã fit (.joblib)
report/          báo cáo
slides/          bản trình bày nhóm
```

## 5. Nguồn hỗ trợ

_(Linh bổ sung công cụ AI và tài liệu tham khảo đã dùng.)_

## 6. Thành viên

Cao Ngọc Hân – Nguyễn An Nhung – Trần Đỗ Khánh Linh
