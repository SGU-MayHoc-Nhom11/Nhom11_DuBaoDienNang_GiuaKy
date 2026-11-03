# QUY ƯỚC CHUNG – NHÓM 11 (cả nhóm cùng theo)

| Mục | Quy ước |
|---|---|
| Bài toán | Hồi quy chuỗi thời gian: dự báo `Global_active_power` (kW) trung bình giờ t+1 |
| Baseline | Naive t-1, Naive t-24, Linear Regression (có chuẩn hóa) |
| Mô hình | Linear Regression, Random Forest, XGBoost. **Gọi thống nhất là "Linear Regression"** (không dùng Ridge) trong mọi tài liệu |
| Chia dữ liệu | Train 12/2006–11/2009 · Test 12/2009–11/2010 theo thời điểm nhãn `t+1` · dùng `time_split()` và `TimeSeriesSplit` 5 fold trong Train |
| Độ đo | RMSE (chọn cấu hình), MAE, R² – luôn lấy từ `src/evaluate.py` |
| Seed | `random_state=42` mọi nơi (`from src.evaluate import SEED`) |
| Test | Không dùng để chọn mô hình/tinh chỉnh. Chỉ chạy **1 lần** cho cấu hình đã chốt (Ngày 5) |
| Rò rỉ dữ liệu | Imputer, scaler chỉ fit trên Train (trong từng fold); không để thông tin giờ t+1 lọt vào đầu vào |
| Tên file | Không dấu, không khoảng trắng; notebook đánh số `01_`…`05_` |
| Dòng dữ liệu | Mọi mô hình gọi `load_model_data()` chung: bỏ 168 dòng đầu chuỗi, nhãn thiếu và dòng thiếu Naive `t-1`/`t-24`; NaN đặc trưng còn lại được impute trong từng fold. Với dữ liệu hiện tại còn 25.545 dòng Train và 8.272 dòng Test. |
| Log | Ghi **ngay khi chạy** bằng `log_run()` trong `src/log_utils.py` vào `logs/experiment_log.xlsx` |
| GitHub | Mỗi người commit bằng tài khoản cá nhân; pull trước khi push; không sửa file của người khác mà không báo |
| Số liệu | Báo cáo = slide = log = notebook. Mỗi con số truy được về 1 dòng log |

## Hợp đồng giữa các file (để nối việc không bị vướng)
- Hân giao `data/processed/hourly_clean.csv`: chỉ số/cột thời gian theo **giờ**, các cột gốc đã resample (trung bình/tổng như phân công).
- Nhung giao `data/processed/features.csv`: **mỗi dòng = giờ t**, các đặc trưng chỉ dùng dữ liệu đến hết giờ t, 1 cột nhãn = công suất giờ t+1 (`forecast_origin`, `target_t_plus_1`). Dòng đầu chuỗi được giữ trong tệp đặc trưng để ghi nhận warm-up, rồi `load_model_data()` loại 168 dòng đầu khi lập tập chung. NaN đặc trưng còn lại được impute riêng trong từng fold.
- Linh nhận `features.csv` và chạy `04_baseline.ipynb`.

## Đã chốt
- `features.csv` dùng `forecast_origin` cho giờ gốc `t` và `target_t_plus_1` cho nhãn.
- Loại 168 dòng warm-up đầu chuỗi khỏi tập mô hình; lưu số dòng này trong `03_features.ipynb` và báo cáo.
- Baseline Naive và Linear Regression được ghi kết quả Test một lần trên đúng tập dòng chung.
