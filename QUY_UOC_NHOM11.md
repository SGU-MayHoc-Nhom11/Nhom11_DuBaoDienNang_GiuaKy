# QUY ƯỚC CHUNG – NHÓM 11 (cả nhóm cùng theo)

| Mục | Quy ước |
|---|---|
| Bài toán | Hồi quy chuỗi thời gian: dự báo `Global_active_power` (kW) trung bình giờ t+1 |
| Baseline | Naive t-1, Naive t-24, Linear Regression (có chuẩn hóa) |
| Mô hình | Linear Regression, Random Forest, XGBoost. **Gọi thống nhất là "Linear Regression"** (không dùng Ridge) trong mọi tài liệu |
| Chia dữ liệu | Train 12/2006–11/2009 · Test 12/2009–11/2010 · chọn/tinh chỉnh bằng `TimeSeriesSplit` 5 fold trong Train |
| Độ đo | RMSE (chọn cấu hình), MAE, R² – luôn lấy từ `src/evaluate.py` |
| Seed | `random_state=42` mọi nơi (`from src.evaluate import SEED`) |
| Test | Không dùng để chọn mô hình/tinh chỉnh. Chỉ chạy **1 lần** cho cấu hình đã chốt (Ngày 5) |
| Rò rỉ dữ liệu | Imputer, scaler chỉ fit trên Train (trong từng fold); không để thông tin giờ t+1 lọt vào đầu vào |
| Tên file | Không dấu, không khoảng trắng; notebook đánh số `01_`…`05_` |
| Log | Ghi **ngay khi chạy**; dùng `log_run()` trong `src/log_utils.py` hoặc nhập tay vào `logs/experiment_log.xlsx` |
| GitHub | Mỗi người commit bằng tài khoản cá nhân; pull trước khi push; không sửa file của người khác mà không báo |
| Số liệu | Báo cáo = slide = log = notebook. Mỗi con số truy được về 1 dòng log |

## Hợp đồng giữa các file (để nối việc không bị vướng)
- Hân giao `data/processed/hourly_clean.csv`: chỉ số/cột thời gian theo **giờ**, các cột gốc đã resample (trung bình/tổng như phân công).
- Nhung giao `data/processed/features.csv`: **mỗi dòng = giờ t**, các đặc trưng chỉ dùng dữ liệu đến hết giờ t, 1 cột nhãn = công suất giờ t+1. Không còn NaN. Nhung báo giúp Linh **tên cột thời gian** và **tên cột nhãn** (đang để `datetime` và `target` trong `04_baseline.ipynb`).
- Linh nhận `features.csv` và chạy `04_baseline.ipynb`.

## Câu hỏi cần chốt trong buổi họp
1. Tên cột thời gian/nhãn trong `features.csv`?
2. Dòng đầu chuỗi mất do lag 168h và rolling 168h: loại bỏ (khuyến nghị) – Nhung ghi số dòng mất.
3. Baseline Naive/Linear Regression có ghi cả kết quả Test để làm mốc không? (Không có siêu tham số nên không rò rỉ; vẫn ghi cờ rõ ràng "Test".)
