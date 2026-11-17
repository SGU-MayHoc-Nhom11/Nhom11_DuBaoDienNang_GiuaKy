# Tổng kết mô hình

Sinh bởi `src/tong_hop_src/tong_ket_mo_hinh_linh.py` (Linh, 15/11/2026). Số liệu đọc nguyên từ `logs/experiment_log.xlsx`, sheet `Experiment_Log`; không huấn luyện, không chạy lại Test.

| File | Nội dung |
|---|---|
| `ket_qua_theo_mo_hinh_dai.csv` | Mỗi dòng một lượt chạy: mô hình, tập đánh giá (CV-Train, Train, Test), ID, RMSE, MAE, R², thời gian |
| `ket_qua_theo_mo_hinh_rong.csv` | Mỗi mô hình một dòng, các cột chỉ số theo từng tập; cột `Nguồn (ID)` ghi mã EXP |

- Không đưa EXP-007 đến EXP-010 vào bảng: đây là lượt chạy cũ ngày 02/11; EXP-010 dùng Test cũ 8.368 mẫu (xem sheet `Huong_dan`).
- EXP-014 không còn trong log (xem `nhat_ky/ghi_chu_EXPERIMENT_LOG_Linh.md`).
- XGBoost mặc định không có dòng Test vì chỉ cấu hình đã chốt mới được chấm Test; ô để trống, không điền số.
- Test dùng đúng 8.272 dòng chung của các mô hình.
