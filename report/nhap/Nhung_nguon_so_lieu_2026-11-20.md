# Nguồn số liệu các mục của Nhung (đối chiếu báo cáo "BaoCao (2)")

Mỗi dòng: số liệu trong báo cáo → file/log gốc. Cột "Báo cáo" cho biết đã có dòng Nguồn dưới chú thích hay chưa.
Đường dẫn đã kiểm tra là có trong repo (20/11/2026).

## A. Cần thêm / sửa dòng "Nguồn:" trong báo cáo

| Vị trí | Hiện trạng | Dòng cần ghi |
|---|---|---|
| Bảng 4.1 (chú thích) | Nguồn viết tắt `…1343_05b_…` | `logs/mo_hinh_log/2026-11-18_1318_05a_random_forest_mac_dinh_Nhung.log`, `…_1343_05b_xgboost_mac_dinh_Nhung.log`, `…_1432_05c_xgboost_gridsearch_Nhung.log`, `…_0000_05d_random_forest_tinh_chinh_Nhung.log`, `…_1613_05e_dac_trung_quan_trong_Nhung.log`; Train (TB fold), CV ± ĐLC: `thi_nghiem/mo_hinh_thi_nghiem/05a…_261118-1327/`, `05b…_261118-1343/`, `05c…_261118-1432/`, `05d…_261118-0011/` (`ket_qua_tung_fold.csv`); Test: `logs/experiment_log.xlsx` EXP-021, 022, 025; kích thước tệp: log 05g `2026-11-19_2201_05g_nen_lai_mo_hinh_Nhung.log` |
| Mục 4.7 (Đặc trưng quan trọng), đoạn số 0,59/0,50/0,66, 0,13–0,17, Spearman 0,69, hệ số +0,563/−0,163 | Chưa có nguồn cho số | `thi_nghiem/mo_hinh_thi_nghiem/05e_dac_trung_quan_trong_Nhung_261118-1613/ty_trong_theo_nhom.csv`, `do_quan_trong_3_mo_hinh.csv`, `he_so_linear_regression.csv`; Spearman: `logs/mo_hinh_log/2026-11-18_1613_05e_dac_trung_quan_trong_Nhung.log` (0,690 và 0,697) |
| Mục 4.9 Trả lời RQ3 | Không có nguồn | `data/phan_tich_sai_so_data/bang_train_cv_test_rmse.csv`; `logs/experiment_log.xlsx` EXP-005, 011, 013, 023 (CV-Train), EXP-020, 021, 022, 025 (Test); ĐLC giữa fold ~0,06: `day6_fold_rmse_cv_train.csv` |
| Mục 3.6 (Pipeline, tinh chỉnh) | Chỉ có nguồn cho Bảng 3.2 | Fold 4.260 → 21.288 dòng, valid 4.257: `ket_qua_tung_fold.csv` (cột n) trong 05c; random_state=42, SimpleImputer median: `src/modeling.py`; EXP-018–022, EXP-025: `logs/experiment_log.xlsx`; commit chốt `a365ecd`, commit chấm Test `7fa7bde` |
| Mục 1.2 (Bài toán) | Không có nguồn | 26 đặc trưng: `src/features.py`; chia Train/Test: `src/split.py`, `QUY_UOC_NHOM11.md` |
| Mục 3.5 (Tạo đặc trưng) | Bảng 3.1 đã có nguồn; đoạn số 34.588×27, 168, 432, 33.817, 25.545, 8.272 đã dẫn log | Thêm: PASSED của `assert_no_future_leakage` ở `logs/dac_trung_log/2026-11-16_2247_03_features.log` |
| Mục 2.x (LR, RF, XGBoost) | Công thức, không số liệu thực nghiệm | Chỉ cần trích dẫn: Hastie 2009, Breiman 2001, Friedman 2001, Chen & Guestrin 2016, Strobl 2007. Kiểm tra các tài liệu này có trong danh mục tham khảo của Linh (L18) |

## B. Dòng cần thêm vào tab "Nguồn số liệu" của sổ thí nghiệm

| Số liệu trong báo cáo | File / log gốc |
|---|---|
| RF mặc định CV 0,5573 ± 0,0556; Train TB fold 0,2146; Test 0,4841; 48,96 MiB | EXP-011, EXP-021; `05a…_261118-1327/ket_qua_tung_fold.csv`; log 05g 19/11 |
| XGB mặc định CV 0,5814 ± 0,0725; Train TB fold 0,2628 | EXP-012; `05b…_261118-1343/ket_qua_tung_fold.csv` |
| XGB tối ưu CV 0,5294 ± 0,0635; Train TB fold 0,4508; khoảng cách 0,079; Test 0,4750; 0,15 MiB | EXP-013, EXP-022; `05c…_261118-1432/bang_cau_hinh_train_valid.csv` (C03) |
| Cấu hình XGB sâu 6, η 0,1, 200 cây: Train 0,3152, CV 0,5451 | cùng file, dòng C08 |
| RF tinh chỉnh CV 0,5370 ± 0,0597; Train TB fold 0,4119; Test 0,4781; 5,08 MiB | EXP-023, EXP-025; `05d…_261118-0011/ket_qua_tung_fold.csv`; commit `7fa7bde` |
| Khoảng cách RF mặc định 0,343, RF tinh chỉnh 0,125, giảm CV 0,0203 | tính từ các dòng trên (CV − Train TB fold) |
| Nhóm "Đo tại t" 0,59 / 0,50 / 0,66; Lịch 0,13–0,17 | `05e…/ty_trong_theo_nhom.csv` |
| Spearman RF–XGB ~0,69; hệ số LR +0,563, −0,163 | log 05e; `data/mo_hinh_data/linear_regression_train_coefficients.csv` |
| RQ3: 0,0721 (13,2%); 0,063; 0,0091; 0,0076 / 0,0031 | tính từ EXP-020…022, 025 và EXP-005, 011, 013, 023 |

## C. Lưu ý phát hiện khi kiểm tra

1. Tên log 05d: báo cáo ghi `2026-11-18_0000_05d_random_forest_tinh_chinh_Nhung.log`. File này có trong repo, nhưng còn thêm `2026-11-17_2331_05d_…` (lần chạy cũ). Giữ nguyên bản 18/11 0000, khớp thư mục `_261118-0011`.
2. Giờ log và giờ thư mục lần chạy lệch nhau (05a: log 1318, thư mục 1327). Khi ghi nguồn nên ghi cả hai để người chấm tìm được.
3. Cột "Train (TB fold)" ở Bảng 4.1 khác "Train toàn tập" trong bảng của Linh (ví dụ RF mặc định 0,2146 so với 0,1999). Báo cáo đã có câu giải thích ở mục 4.5; Bảng 4.2 của Linh nên ghi rõ cột Train là loại nào.
4. Sổ thí nghiệm có EXP-010 = 0,4737 (XGB tối ưu, Test, bản 02/11) lệch với 0,4750 (EXP-022). Báo cáo dùng 0,4750; không dẫn EXP-010.
5. Câu "Ký hiệu này cần thống nhất với Linh ở mục 2.1–2.3" ở mục 1.2 là ghi chú nội bộ, xóa trước khi nộp. Dòng "(Nhung viết. Mỗi con số thêm một dòng…)" ở mọi mục cũng xóa trước khi nộp.
