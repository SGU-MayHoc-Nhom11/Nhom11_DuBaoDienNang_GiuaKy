# Biên bản họp nhóm 11 – ngày 17/11/2026 (H8, BẢN NHÁP)

- **Thành viên:** Cao Ngọc Hân (nhóm trưởng), Trần Đỗ Khánh Linh, Nguyễn An Nhung
- **Hình thức:** trao đổi qua tin nhắn nhóm và GitHub (PR #102 → #106)
- **Người ghi:** Hân
- **Trạng thái:** nháp, chờ 3 người xác nhận ở mục 6. Mục 3 điền 18/11 sau N6; mục 4 điền khi chốt báo cáo.

## 1. Chốt EDA: phát hiện → quyết định tiền xử lý

Nguồn: `data/eda_data/eda_00_kho_khan_xu_ly.csv` (sinh từ `notebooks/eda_notebooks/00_EDA_tong_hop_Han.ipynb`, log `logs/eda_log/2026-11-14_0141_00_EDA_tong_hop_Han.log`). Số trong bảng chép nguyên từ file, không tính lại.

| STT | Phát hiện | Bằng chứng | Quyết định | Ở đâu |
|---|---|---|---|---|
| 1 | Giá trị thiếu ghi theo 2 kiểu khác nhau | 6 cột ghi thiếu bằng '?' (25.979 dòng mỗi cột); Sub_metering_3 để trống (25.979 dòng). Đọc mặc định thì 6/7 cột đo thành chuỗi | Khai báo na_values='?' khi đọc để mọi cột đo thành số, ô trống tự thành NaN | 01_cleaning, mục 1 |
| 2 | Thời gian lưu ở 2 cột chuỗi, định dạng ngày kiểu Pháp | Date dạng dd/mm/yyyy, Time dạng hh:mm:ss; 2.075.259 dòng, bước 1 phút, 0 mốc trùng | Gộp Date và Time thành datetime với format '%d/%m/%Y %H:%M:%S' (không để pandas tự đoán, tránh lẫn ngày/tháng) | 01_cleaning, mục 1 |
| 3 | Tháng đầu và tháng cuối không đủ | 2006-12 chỉ có 49% số phút, 2010-11 có 86% | Không so sánh trực tiếp 2 tháng này với tháng khác; khi tính trung bình theo năm dùng năm vận hành tháng 12 đến tháng 11 | 02_E0.6 (xu hướng dài hạn) |
| 4 | Thiếu thành từng khoảng liền nhau, có khoảng kéo dài nhiều ngày | 25.979 phút thiếu (1.25%) chia thành 71 khoảng; 7 khoảng dài hơn 2 giờ, dài nhất 120.4 giờ; thiếu dồn vào vài tháng (cao nhất 08/2010: 16.2%) | Không điền nhãn mục tiêu; đầu vào chỉ điền tiến tối đa 2 giờ và có cờ báo thiếu; khoảng dài để NaN | 01_cleaning, mục 4 và 8 |
| 5 | Phân bố lệch phải, công tơ phụ phần lớn bằng 0 | Global_active_power skew = 1.79; Sub_metering_1 bằng 0 ở 91.7% số phút, Sub_metering_2 70.1% | Ngoại lệ theo IQR chỉ đánh dấu, không xoá (đỉnh tiêu thụ là hành vi thật); với công tơ phụ IQR không dùng được vì đa số bằng 0 | 01_cleaning, mục 6 |
| 6 | Các cột khác đơn vị và khác thang đo | kW, kVAR, V, A, Wh/phút; Voltage quanh 241 V trong khi công suất quanh 1.09 kW | Khi gộp theo giờ: lấy trung bình cho 4 biến điện, lấy tổng cho 3 công tơ phụ (Wh); Linear Regression dùng StandardScaler | 01_cleaning, mục 7; pipeline mô hình |
| 7 | Global_intensity gần như trùng với biến mục tiêu | r = 0.999 ở mức phút, vì công suất ≈ điện áp × dòng điện | Không dùng Global_intensity của cùng giờ cần dự báo; chỉ dùng giá trị của các giờ trước (trễ) làm đặc trưng | 03_features |
| 8 | Tổng công tơ phụ đôi khi lớn hơn điện năng cả hộ | 1.050 phút (0.051%), lệch nhiều nhất 2.4 Wh | Chỉ ghi nhận, không sửa (sai số làm tròn và sai số đo của công tơ) | 01_cleaning, mục 5 |
| 9 | Dữ liệu mức phút rất nhiễu | Trung bình mỗi phút công suất đổi 0.084 kW; 1.93% số lần đổi hơn 1 kW trong 1 phút | Gộp thành trung bình theo giờ và dự báo giờ kế tiếp (giờ hợp lệ khi có ít nhất 30 phút đo được) | 01_cleaning, mục 7 |

## 2. Quy ước repo đã chốt ngày 17/11

1. **Thư mục con đặt đuôi theo thư mục cha**, giống `logs/eda_log/`:
   `notebooks/<bước>_notebooks/`, `data/<bước>_data/`, `figures/<bước>_figures/`, `logs/<bước>_log/`, `thi_nghiem/<bước>_thi_nghiem/`.
   Các bước: `mo_ta_goc`, `tien_xu_ly`, `eda`, `dac_trung`, `baseline`, `mo_hinh`, `phan_tich_sai_so`, `nhap_wandb`, `gom_cum`, `tong_hop`.
   Giữ nguyên: `data/raw/`, `data/processed/` (chỉ `hourly_clean.csv`, `features.csv`). (Hân: c3bfb65, 42fb044, 2f90eca, ff127de)
2. **`src/`:** file dùng chung (`split`, `evaluate`, `log_utils`, `modeling`, `features`, `run_model_comparison`, `notebook_logging`, `execute_notebook_linh`, `day5_test_evaluation`) ở gốc `src/`; script riêng từng bước trong `src/<bước>_src/`. (2f90eca)
3. **Kết quả từng lần chạy:** gọi `luu_lan_chay(buoc=..., ma=..., ten=..., nguoi=...)` trong `src/log_utils.py` (Linh, L25, c2f6a8e). Hàm tạo `thi_nghiem/<bước>_thi_nghiem/<mã>_<tên>_<YYMMDD-HHMM>/` gồm `config.json`, `ket_qua_tung_fold.csv` (Train và Valid mỗi fold), `tom_tat.json`. Các thư mục 05a, 05b, 05c, baseline cũ đã dời vào `mo_hinh_thi_nghiem/`, `baseline_thi_nghiem/` (ff127de).
4. **Demo:** `app/app.py` ở gốc repo (Nhung, N5, 7c1fa5e).
5. **File mô hình lớn:** Random Forest mặc định nén lại bằng `compress=9`, `models/random_forest_default_train_z9.joblib` 51.334.197 byte (49,0 MiB), dưới giới hạn 50 MiB nên để trên GitHub; dự đoán 20 dòng Train giống hệt file cũ, không train lại, không chạy Test (Nhung, 05g, 3bd5355; bảng `thi_nghiem/mo_hinh_thi_nghiem/05g_nen_lai_mo_hinh_Nhung/bang_so_sanh_nen.csv`).
6. **Kiểm tra chéo:** chạy Restart + Run All trên máy mình từ `main` mới nhất; **không commit notebook của người khác**; log đặt trong `logs/<bước>_log/kiem_tra_cheo/` với đuôi `_KT_<Tên>`; nhận xét ghi vào tab Kiểm tra chéo của sổ thí nghiệm, commit `[Ten][KT]`. Lý do: ô log đang đặt cứng tên người làm notebook nên lượt chạy của người khác bị ghi sai người chạy (sự việc N7 ngày 17/11, Hân xử lý ở ed39aad). Việc cần làm: ô log lấy tên từ `git config user.name`.
7. **Không chạy lại Test**, trừ N2 chấm Test một lần cho cấu hình chốt bằng CV-Train.
8. **Tải kết quả lên Drive mỗi ngày (C14):** ai chạy notebook thì trong ngày tải thư mục lần chạy, log và bảng lên Drive `Nhom11_CuoiKy_KetQua` (thư mục con đúng bước) và dán link vào tab Kết quả. Mỗi người mỗi ngày có một GitHub Issue C14; việc có chạy notebook mà chưa tải thì chưa được đóng issue. Commit ghi `(#số issue)`, mô tả PR ghi `Closes #số` để issue tự nối với commit.

## 3. Mô hình cuối (Nhung chốt ở N6, commit a365ecd, 17/11 23:56)

- **Mô hình cuối: XGBoost tối ưu**, chọn **chỉ bằng RMSE CV-Train** (TimeSeriesSplit 5 fold trong Train, 26 đặc trưng), trước khi chấm Test RF tinh chỉnh.
- RMSE CV-Train: XGBoost tối ưu 0,5294 (EXP-013) < RF tinh chỉnh 0,5370 (EXP-023, 05d, GridSearchCV 24 cấu hình, chọn max_depth 12, max_features 0.5, min_samples_leaf 5) < RF mặc định 0,5573 (EXP-011). Nguồn: `logs/experiment_log.xlsx`, `thi_nghiem/mo_hinh_thi_nghiem/05d_random_forest_tinh_chinh_Nhung_261117-2341/`.
- RMSE Test (mỗi mô hình chấm một lần): XGBoost tối ưu 0,4750 (EXP-022, giữa kỳ); RF tinh chỉnh 0,4781 (EXP-025, N2, 18/11, sau khi đã chốt N6); RF mặc định 0,4841 (EXP-021). Test không dùng để chọn mô hình.
- Mô hình đã lưu: `models/xgboost_best_train_cv.joblib`; RF tinh chỉnh `models/random_forest_tuned_train_z9.joblib` (để so sánh).

## 4. Tỷ lệ đóng góp (điền khi chốt báo cáo)

| Thành viên | Việc chính | Tỷ lệ |
|---|---|---|
| Cao Ngọc Hân | | |
| Trần Đỗ Khánh Linh | | |
| Nguyễn An Nhung | | |

## 5. Việc tồn sau ngày 17/11

- Linh: chạy lại 04a–04c bằng `baseline_cv.py` mới (b4daa94) để có thư mục lần chạy và Train từng fold; chuyển `logs/wandb_links_06_Linh.csv` vào `logs/phan_tich_sai_so_log/`.
- Nhung: N1 (05d tinh chỉnh RF bằng CV-Train), N2 (chấm Test một lần), N4 (W&B), N6 (chốt mô hình cuối).
- Hân: H9 (kiểm tra chéo 04a–04c sau khi Linh chạy lại), H5 (ô log 05_models sau N1, N2).

## 6. Xác nhận

| Thành viên | Đồng ý | Ngày |
|---|---|---|
| Cao Ngọc Hân | | |
| Trần Đỗ Khánh Linh | | |
| Nguyễn An Nhung | | |
