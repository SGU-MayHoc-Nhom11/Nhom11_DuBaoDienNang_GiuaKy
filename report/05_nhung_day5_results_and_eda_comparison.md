# Ngày 5 — Đánh giá Test và diễn giải mô hình (Nhung)

> **Trạng thái đối chiếu log:** bản nháp, chưa đồng bộ đầy đủ. Workbook riêng `logs/experiment_log_nhung_day5_test.xlsx` hiện còn các dòng Test cũ EXP-004–EXP-008; kết quả Test hiện tại được lưu trong `logs/day5_test_metrics.json` với ID EXP-018–EXP-022. Các dòng CV-Train, Train và 8 ứng viên GridSearchCV hiện chưa có trong workbook riêng, nên các ID trong báo cáo chưa thể kiểm tra đầy đủ từ workbook này.

## 1. Phạm vi và nguyên tắc

Tập so sánh dùng chung được tạo bằng `load_model_data()`: bỏ 168 dòng warm-up đầu chuỗi, dòng thiếu nhãn và dòng không có đủ dự báo Naive `t-1` hoặc `t-24`. Từ 34.588 dòng đặc trưng, còn 33.817 dòng dùng chung. Chia bằng `time_split()` theo thời điểm nhãn `t+1`: Train 25.545 dòng, Test 8.272 dòng. Forecast origin cuối của features.csv là 26/11/2010 20:00, nhưng nhãn t+1 tại 21:00 bị thiếu nên bị loại. Nhãn Test cuối được chấm là 26/11/2010 20:00 (forecast origin 19:00); dữ liệu không bao phủ hết tháng 11/2010.

RF, XGBoost mặc định, XGBoost tối ưu và Linear Regression được CV/fit lại trên cùng 25.545 dòng Train. GridSearchCV chọn `learning_rate=0.05`, `max_depth=6`, `n_estimators=100` theo RMSE CV-Train 0,5294. Hai baseline Naive lấy từ các cột trễ được tạo trong loader chung.

**Test không được dùng để chọn mô hình hay tinh chỉnh tham số.** XGBoost được chốt trước bằng RMSE CV-Train trên tập Train chung; Test chỉ là đánh giá cuối cùng và mọi baseline được chấm trên cùng 8.272 dòng.

### Train và CV-Train

CV-Train là trung bình 5 fold theo thời gian; Train là metric in-sample sau khi fit toàn Train. Khoảng cách giữa hai cột giúp xem mức độ khớp Train.

| Mô hình | RMSE CV-Train | RMSE Train |
|---|---:|---:|
| Random Forest mặc định | 0,5573 | 0,1999 |
| XGBoost mặc định | 0,5814 | 0,3453 |
| XGBoost tối ưu | 0,5294 | 0,4697 |
| Linear Regression | 0,5933 | 0,6021 |

## 2. Kết quả Test

| Mô hình | Số mẫu chấm | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| XGBoost tối ưu | 8.272 | 0,4750 | 0,3292 | 0,6504 |
| Random Forest mặc định | 8.272 | 0,4841 | 0,3365 | 0,6367 |
| Linear Regression | 8.272 | 0,5471 | 0,3941 | 0,5361 |
| Naive t−1 | 8.272 | 0,6282 | 0,4156 | 0,3884 |
| Naive t−24 | 8.272 | 0,8411 | 0,5721 | −0,0964 |

Tất cả mô hình được chấm trên cùng 8.272 nhãn quan sát sau khi loại dòng thiếu Naive. R² âm của Naive t−24 cho thấy baseline này kém hơn dự báo bằng trung bình trên các mẫu được chấm.

XGBoost và RF có sai số Test thấp hơn Linear Regression và hai baseline trong kết quả đã chốt. Đây là mô tả đánh giá cuối cùng, **không phải căn cứ để quay lại chọn hoặc tinh chỉnh mô hình**.

Thời gian Test trong log là thời gian dự đoán bằng mô hình đã fit trên Train; Naive chỉ cần dịch nhãn theo thời gian.

## 3. Feature Importance và đối chiếu EDA

### 3.1. Nhóm biến quan trọng

`Global_intensity_at_t` đứng đầu importance của RF (0,4720) và XGBoost (0,5992). Điều này phù hợp với EDA trễ tại mục 4.5.3: cường độ dòng điện tại giờ t tương quan với công suất giờ t+1 ở mức Pearson 0,7137 và Spearman 0,7539. Đây là liên hệ dự báo, không chứng minh quan hệ nhân quả.

`power_lag_1h` đứng thứ hai ở hai mô hình cây (importance RF 0,0888; XGBoost 0,0869), đồng thời có hệ số chuẩn hóa lớn nhất ở Linear Regression (+0,5630). EDA tại mục 4.5.3 ghi nhận công suất giờ t với công suất giờ t+1 có Pearson 0,7135 và Spearman 0,7561. Kết quả nhất quán với tính liên tục ngắn hạn của chuỗi.

Thông tin thời gian trong ngày cũng được sử dụng: RF xếp `hour` thứ 3, `hour_sin` thứ 5 và `hour_cos` thứ 6; XGBoost xếp `hour_cos` thứ 3, `hour` thứ 4 và `hour_sin` thứ 5. EDA cho thấy công suất trung bình đạt đỉnh lúc 20h (1,899 kW) và thấp nhất lúc 4h (0,444 kW), phù hợp với vai trò của đặc trưng giờ.

`Sub_metering_3_at_t` có tương quan trễ Pearson 0,4546 và Spearman 0,4744 trong EDA; biến này xếp thứ 4 ở RF (0,0347) và thứ 7 ở XGBoost (0,0178). Các cờ thiếu/điền và `n_valid_min_at_t` có importance thấp trong RF; với cấu hình và dữ liệu này, chúng bổ sung ít thông tin dự báo hơn các phép đo và biến lịch.

### 3.2. Đọc hệ số Linear Regression

Hệ số được tính sau khi chuẩn hóa đặc trưng. Ví dụ, hệ số `power_lag_1h` +0,5630 nghĩa là khi đặc trưng tăng một độ lệch chuẩn, dự báo tăng khoảng 0,5630 kW nếu giữ các đặc trưng khác cố định. `Global_intensity_at_t` có hệ số +0,3545. Đây là hệ số hồi quy đa biến có điều kiện, không phải tương quan đơn biến.

Một số hệ số Sub_metering âm dù tương quan EDA đơn biến không âm. Điều này có thể xảy ra vì các phép đo điện liên quan và cùng nằm trong hồi quy: LR mô tả đóng góp riêng phần sau khi giữ những biến khác cố định, trong khi EDA tính tương quan từng cặp. Không diễn giải dấu hệ số là quan hệ nhân quả. RF dùng importance impurity; XGBoost dùng importance gain mặc định của estimator. Không so sánh trực tiếp độ lớn importance giữa hai thuật toán.

## 4. Pipeline và mã nguồn

Sơ đồ đi từ `hourly_clean.csv` qua tạo đặc trưng, lọc dòng chung, chia thời gian theo nhãn `t+1`, huấn luyện/chọn mô hình chỉ trên Train, đánh giá Test và diễn giải. `src/run_model_comparison.py` được cấu hình ghi kết quả bằng `log_run()` vào log riêng `logs/experiment_log_nhung_day5_test.xlsx` và cập nhật checkpoint; `src/evaluate.py` tính RMSE, MAE, R²; `src/day5_interpretation.py` trích importance và hệ số.

## 5. Tệp bàn giao

- Đường dẫn log riêng: `logs/experiment_log_nhung_day5_test.xlsx`.
- Checkpoint metrics: `logs/day5_test_metrics.json`.
- Bảng importance RF/XGBoost: `data/processed/feature_importance_train_models.csv`.
- Bảng hệ số LR: `data/processed/linear_regression_train_coefficients.csv`.
- Biểu đồ importance RF/XGBoost, hệ số LR và sơ đồ pipeline: `figures/05_*.png` cùng bản `.svg`.
- Mã nguồn: `src/run_model_comparison.py`, `src/day5_interpretation.py`, `src/split.py`.
