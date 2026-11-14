# Nhóm 11 – Dự báo công suất tiêu thụ điện năng hộ gia đình

Bài toán là hồi quy chuỗi thời gian có giám sát: dự báo `Global_active_power` trung bình của giờ kế tiếp, `t+1`, từ thông tin đã có đến hết giờ `t`.

## 1. Nguồn dữ liệu (Hân)

- Bộ dữ liệu: *Individual Household Electric Power Consumption* – Hebrail & Bérard (2012), UCI Machine Learning Repository.
- DOI: `10.24432/C58K54`; giấy phép: CC BY 4.0.
- Ngày tải: 30/10/2026.
- Tệp ZIP trong `data/raw/`: `individual+household+electric+power+consumption.zip` (19,68 MB). Giải nén thành `household_power_consumption.txt` (126,80 MB; không đưa lên GitHub vì vượt giới hạn dung lượng).
- SHA-256:
  - ZIP: `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`
  - TXT: `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7`
- Dữ liệu có 2.075.259 dòng, 9 cột, ghi nhận mỗi phút từ 16/12/2006 17:24 đến 26/11/2010 21:02. Xem thêm `data/raw_data_info.md`.

Giải nén trong PowerShell từ thư mục gốc repo:

```powershell
Expand-Archive -LiteralPath 'data/raw/individual+household+electric+power+consumption.zip' -DestinationPath 'data/raw'
Get-FileHash 'data/raw/household_power_consumption.txt' -Algorithm SHA256
```

Trên macOS/Linux, dùng `unzip` và `sha256sum` hoặc `shasum -a 256` để giải nén và kiểm tra mã băm.

## 2. Mô hình và cách đánh giá (Nhung)

Đầu vào là 26 đặc trưng được tạo trong `notebooks/03_features.ipynb`. Mọi mô hình dùng cùng tập dòng: loại 168 dòng warm-up đầu chuỗi, nhãn thiếu và dòng không tính được dự báo Naive `t−1` hoặc `t−24`. Còn 33.817 dòng; chia theo thời điểm nhãn `t+1` thành 25.545 dòng Train và 8.272 dòng Test.

Các mô hình gồm Naive `t−1`, Naive `t−24`, Linear Regression, Random Forest mặc định, XGBoost mặc định và XGBoost tinh chỉnh. Pipeline dùng `SimpleImputer(strategy="median")` để điền đầu vào thiếu; bộ điền được fit riêng trong từng fold. Linear Regression còn dùng `StandardScaler`; mô hình cây không cần chuẩn hóa. Seed cho mô hình có yếu tố ngẫu nhiên là `random_state=42`.

Chọn cấu hình bằng `TimeSeriesSplit` 5-fold bên trong Train. `GridSearchCV` thử 8 cấu hình XGBoost và xếp hạng theo RMSE CV-Train. Cấu hình đã chốt: `learning_rate=0.05`, `max_depth=6`, `n_estimators=100`. MAE và R² dùng để diễn giải; Test chỉ đánh giá cấu hình đã chốt, không dùng để chọn mô hình hay tham số.

## 3. Cài đặt và chạy lại

Từ thư mục gốc repo, tạo môi trường và cài thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Trên macOS/Linux, lệnh kích hoạt môi trường là `source .venv/bin/activate`. Trong VS Code, chọn môi trường `.venv` làm kernel cho notebook.

Chạy lần lượt các bước chuẩn bị dữ liệu:

| Bước | Notebook | Kết quả |
|---|---|---|
| 0 | `notebooks/eda/00_E0.1` → `00_E0.3` | EDA dữ liệu thô mức phút (trước tiền xử lý): cách ghi, giá trị thiếu, phân bố, quan hệ giữa các cột; bảng khó khăn dữ liệu, hình `00_*` |
| 1 | `notebooks/01_cleaning.ipynb` | `data/processed/hourly_clean.csv` (34.588 giờ), bảng kiểm soát chất lượng và hình `01_*` |
| 2 | `notebooks/eda/02_E0.4` → `02_E0.8` | EDA dữ liệu theo giờ trả lời RQ1, RQ2: bảng `data/eda_rq*.csv` và hình `02_*` |
| – | `notebooks/eda/00_EDA_tong_hop_Han.ipynb` | Bản gộp E0.1 → E0.8 đọc từ trên xuống (sinh bằng `notebooks/eda/gop_eda.py`); `data/eda_00_kho_khan_xu_ly.csv`, `data/eda_goi_y_nhan_xet.md` |
| 3 | `notebooks/03_features.ipynb` | `data/processed/features.csv` |
| 4 | `notebooks/04_baseline.ipynb` | Kết quả Naive và Linear Regression (CV-Train, Train), hình `04_*` |
| 5 | `notebooks/05_models.ipynb` | Bảng tổng hợp kết quả mô hình đọc từ `logs/experiment_log.xlsx` |
| 6 | `notebooks/06_phan_tich_sai_so.ipynb` | Tính lại 5 kết quả Test từ mô hình đã lưu, phân tích sai số, hình `06_*` |

`notebooks/04_baseline.ipynb` là notebook baseline; mặc định `WRITE_LOG=False`. `notebooks/05_models.ipynb` chỉ đọc `logs/experiment_log.xlsx` để trình bày kết quả nhóm, không huấn luyện mô hình và không ghi vào workbook. Không bật `WRITE_LOG` nếu không chủ động ghi log chung.

Script huấn luyện và chấm Test cho Random Forest, XGBoost (phần của Nhung):

```powershell
python -m src.run_model_comparison
```

Lệnh này chạy CV-Train, fit trên toàn Train rồi đánh giá Test một lần, ghi kết quả vào `logs/experiment_log.xlsx` và `logs/day5_test_metrics.json`, lưu pipeline RF/XGBoost vào `models/`. Kết quả của lượt chạy đã có trong log (EXP-011 đến EXP-022, lưới XGBoost mã D6-NH-C01 đến C08 ở sheet `xgb_grid_candidates`). Script tự từ chối chạy khi log đã có kết quả Test, nên không chấm Test lần hai. Để kiểm chứng kết quả mà không huấn luyện lại, mở `notebooks/06_phan_tich_sai_so.ipynb`: notebook tính lại 5 kết quả Test từ mô hình đã lưu, lệch 0,0000 so với log.

Để tạo bảng importance và hệ số Linear Regression từ các mô hình đã lưu:

```powershell
python -m src.day5_interpretation
```

Lệnh này tạo `data/processed/feature_importance_train_models.csv`, `data/processed/linear_regression_train_coefficients.csv` và các hình `figures/05_*.png`/ `.svg`; không đánh giá Test.

**Lưu ý:** Test cho kết quả hiện tại đã được đánh giá một lần. Không chạy lại `src.run_model_comparison` chỉ để xem hoặc cập nhật README.

## 4. Cấu trúc thư mục

```text
data/raw/        dữ liệu gốc
data/processed/  hourly_clean.csv, features.csv và bảng kết quả đặc trưng
notebooks/       làm sạch, tạo đặc trưng, baseline, tổng hợp kết quả và phân tích sai số
  eda/           8 notebook EDA con (E0.1–E0.8), bản gộp 00_EDA_tong_hop_Han, gop_eda.py
    phien_ban_cu/  các phiên bản cũ (02_eda các ngày 01/11, 07/11; bản nháp 13/11)
  phien_ban_cu/   các phiên bản cũ của 01_cleaning lấy từ lịch sử Git (01/11, 13/11)
src/             tạo đặc trưng, chia dữ liệu, huấn luyện, đánh giá và diễn giải
figures/         hình kết quả .png/.svg
logs/            experiment_log.xlsx (nhật ký thực nghiệm), checkpoint Test day5_test_metrics.json, log chạy notebook (*.log)
  eda_log/       log từng lần chạy các notebook EDA
models/          pipeline đã fit (.joblib)
nhat_ky/         nhật ký cá nhân từng ngày của mỗi thành viên (<Tên>.md)
evidence/        ảnh chụp minh chứng: trang W&B project cuoi-ky-du-bao-dien-nang, sổ thí nghiệm Google Sheet
report/          báo cáo
slides/          bản trình bày nhóm
```

## 5. Nguồn hỗ trợ

-	Claude, ChatGPT, Gemini và NotebookLM được dùng hỗ trợ trình bày, rà soát câu chữ, tra cứu cú pháp và khái niệm, tóm tắt tài liệu, và kiểm tra chéo tính nhất quán giữa báo cáo, mã nguồn và Experiment Log.
-	Toàn bộ số liệu do mã nguồn nhóm tính, AI không tạo dữ liệu hay kết quả thực nghiệm.
-	Nội dung được kiểm tra lại và người thực hiện chịu trách nhiệm về phần mình nộp.

## 6. Thành viên

Cao Ngọc Hân – Nguyễn An Nhung – Trần Đỗ Khánh Linh
