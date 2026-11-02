# Ngày 5 — Đánh giá Test và diễn giải mô hình (Nhung)

## 1. Phạm vi và nguyên tắc

Test được xác định theo thời điểm của nhãn `t+1`: từ 01/12/2009 đến trước 01/12/2010. Train gồm các nhãn trước 01/12/2009. Dữ liệu thực tế kết thúc ở forecast origin 26/11/2010 20:00, tức nhãn cuối có thể đánh giá là 26/11/2010 21:00; không có quan sát đến hết tháng 11/2010.

XGBoost đã được đánh giá và ghi ở EXP-004 trước đó; lần hoàn thiện này dùng lại đúng dòng ấy, không chạy dự đoán XGBoost lần nữa. Random Forest dùng mô hình `.joblib` đã fit trên Train. Linear Regression được fit bằng pipeline median imputer + StandardScaler trên Train rồi đánh giá Test. Hai baseline Naive dùng độ trễ nhãn theo định nghĩa trong `notebooks/04_baseline.ipynb`.

**Test không được dùng để chọn mô hình hay tinh chỉnh tham số.** XGBoost được chốt trước bằng RMSE CV-Train; Test chỉ là đánh giá cuối cùng.

## 2. Kết quả Test

| Mô hình | Số mẫu chấm | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| XGBoost tối ưu (đã có EXP-004) | 8.368 | 0,4737 | 0,3287 | 0,6511 |
| Random Forest mặc định | 8.368 | 0,4837 | 0,3361 | 0,6362 |
| Linear Regression | 8.368 | 0,5463 | 0,3936 | 0,5361 |
| Naive t−1 | 8.364 | 0,6272 | 0,4148 | 0,3881 |
| Naive t−24 | 8.272 | 0,8411 | 0,5721 | −0,0964 |

XGBoost, RF và Linear Regression được chấm trên cùng 8.368 nhãn quan sát. Naive t−1 và Naive t−24 cần nhãn quá khứ tương ứng; các giờ không có giá trị lag bị bỏ nên số mẫu lần lượt là 8.364 và 8.272. Khi so baseline Naive với các mô hình khác cần nêu khác biệt này. R² âm của Naive t−24 cho thấy baseline này kém hơn dự báo bằng trung bình trên các mẫu được chấm.

XGBoost và RF có sai số Test thấp hơn Linear Regression và hai baseline trong kết quả đã chốt. Đây là mô tả đánh giá cuối cùng, **không phải căn cứ để quay lại chọn hoặc tinh chỉnh mô hình**.

Thời gian trong log không hoàn toàn so sánh trực tiếp: LR gồm fit trên Train và dự đoán Test; RF là thời gian dự đoán bằng pipeline đã fit; Naive chỉ tính vector hóa; XGBoost lấy thời gian dự đoán từ EXP-004.

## 3. Feature Importance và đối chiếu EDA của Hân

### 3.1. Nhóm biến quan trọng

`Global_intensity_at_t` đứng đầu importance của RF (0,4712) và XGBoost (0,6203). Điều này phù hợp với EDA trễ của Hân: cường độ dòng điện tại giờ t tương quan với công suất giờ t+1 ở mức Pearson 0,7137 và Spearman 0,7539. Đây là liên hệ dự báo, không chứng minh quan hệ nhân quả.

`power_lag_1h` đứng thứ hai ở hai mô hình cây (importance RF 0,0905; XGBoost 0,0782), đồng thời có hệ số chuẩn hóa lớn nhất ở Linear Regression (+0,5323). EDA của Hân ghi nhận công suất giờ t với công suất giờ t+1 có Pearson 0,7135 và Spearman 0,7561. Kết quả nhất quán với tính liên tục ngắn hạn của chuỗi.

Thông tin thời gian trong ngày cũng được sử dụng: RF xếp `hour` thứ 3, `hour_sin` thứ 5 và `hour_cos` thứ 6; XGBoost cũng xếp nhóm giờ trong top 5. EDA cho thấy công suất trung bình đạt đỉnh lúc 20h (1,899 kW) và thấp nhất lúc 4h (0,444 kW), phù hợp với vai trò của đặc trưng giờ.

`Sub_metering_3_at_t` có tương quan trễ Pearson 0,4546 và Spearman 0,4744 trong EDA; biến này thuộc nhóm importance tương đối cao của mô hình cây. Các cờ thiếu/điền và `n_valid_min_at_t` có importance thấp trong RF; với cấu hình và dữ liệu này, chúng bổ sung ít thông tin dự báo hơn các phép đo và biến lịch.

### 3.2. Đọc hệ số Linear Regression

Hệ số được tính sau khi chuẩn hóa đặc trưng. Ví dụ, hệ số `power_lag_1h` +0,5323 nghĩa là khi đặc trưng tăng một độ lệch chuẩn, dự báo tăng khoảng 0,5323 kW nếu giữ các đặc trưng khác cố định. `Global_intensity_at_t` có hệ số +0,3910. Đây là hệ số hồi quy đa biến có điều kiện, không phải tương quan đơn biến.

Một số hệ số Sub_metering âm dù tương quan EDA đơn biến không âm. Điều này có thể xảy ra vì các phép đo điện liên quan và cùng nằm trong hồi quy: LR mô tả đóng góp riêng phần sau khi giữ những biến khác cố định, trong khi EDA tính tương quan từng cặp. Không diễn giải dấu hệ số là quan hệ nhân quả. RF dùng importance impurity; XGBoost dùng importance gain mặc định của estimator. Không so sánh trực tiếp độ lớn importance giữa hai thuật toán.

## 4. Pipeline và mã nguồn

Sơ đồ đi từ `hourly_clean.csv` qua tạo đặc trưng, chia thời gian, huấn luyện/chọn mô hình chỉ trên Train, đánh giá Test và diễn giải. Mỗi bước ghi file code và đầu ra. `src/day5_test_evaluation.py` lưu checkpoint Test; `src/evaluate.py` tính RMSE, MAE, R²; `src/day5_interpretation.py` trích importance và hệ số; `src/day5_pipeline_diagram.py` sinh sơ đồ.

## 5. Tệp bàn giao

- Log các mô hình Test của Nhung: `logs/experiment_log_nhung_day5_test.xlsx`.
- Checkpoint metrics: `logs/day5_test_metrics.json`.
- Bảng importance RF/XGBoost: `data/processed/feature_importance_train_models.csv`.
- Bảng hệ số LR: `data/processed/linear_regression_train_coefficients.csv`.
- Biểu đồ importance RF/XGBoost, hệ số LR và sơ đồ pipeline: `figures/05_*.png` cùng bản `.svg`.
- Mã nguồn: `src/day5_test_evaluation.py`, `src/day5_interpretation.py`, `src/day5_pipeline_diagram.py`.
