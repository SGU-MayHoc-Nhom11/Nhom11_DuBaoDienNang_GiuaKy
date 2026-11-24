# Nhóm 11 – Dự báo công suất tiêu thụ điện năng hộ gia đình

Thành viên:

| Họ tên | MSSV | Vai trò | GitHub cá nhân |
|---|---|---|---|
| Cao Ngọc Hân | 3124411083 | Nhóm trưởng; dữ liệu, EDA, gom cụm, đóng gói | https://github.com/miuca13 |
| Trần Đỗ Khánh Linh | 3124411151 | Thiết kế thực nghiệm, baseline, phân tích sai số, gộp báo cáo, poster | https://github.com/L83y12 |
| Nguyễn An Nhung | 3124411203 | Bài toán, đặc trưng, mô hình, demo, slide | https://github.com/nguyenannhung9-afk |

Tỷ lệ đóng góp (%) của từng người: điền sau khi nhóm chốt ở biên bản H8, mục 4 (`evidence/bien_ban_hop_2026-11-17.md`), cùng số với bảng thành viên trong báo cáo (L16).

README này là bản đồ để rà repo: mỗi file và thư mục ghi **ai làm** và **commit nào**. Có thể kiểm lại bằng `git log --follow -- <đường dẫn>`. Ngày 17/11/2026 Hân gom notebook và log theo từng bước, lấy `notebooks/eda_notebooks/` và `logs/eda_log/` làm mẫu. Thư mục con đặt đuôi theo thư mục cha giống `logs/eda_log/`: `eda_notebooks/`, `eda_data/`, `eda_figures/`; script riêng của từng bước nằm trong `src/<bước>_src/`, file dùng chung giữ ở gốc `src/`. Lịch sử từng file vẫn còn, xem bằng `git log --follow`. Nhật ký trước 17/11 ghi đường dẫn cũ (`notebooks/<tên>.ipynb`, `logs/<tên>.log`).

## 1. Bài toán

- **Bài toán:** hồi quy chuỗi thời gian có giám sát. Dự báo `Global_active_power` (kW) trung bình của giờ kế tiếp `t+1`, từ thông tin có đến hết giờ `t`.
- **Đầu vào:** 26 đặc trưng tạo trong `notebooks/dac_trung_notebooks/03_features.ipynb`: trễ 1, 24, 168 giờ; trung bình và độ lệch chuẩn trượt 3, 24, 168 giờ; 6 phép đo tại `t`; lịch của `t+1`; cờ thiếu/điền; số phút đo.
- **Đầu ra:** một số thực, công suất trung bình giờ `t+1`.
- **Thước đo:** RMSE (chọn cấu hình), MAE, R², tính bằng `src/evaluate.py`.
- **Câu hỏi nghiên cứu:** RQ1 công suất thay đổi theo thời gian thế nào; RQ2 các biến đo liên hệ thế nào với công suất; RQ3 các mô hình khác nhau thế nào về sai số dự báo `t+1`.

## 2. Cách nhóm giải quyết và vì sao ghi log

1. EDA dữ liệu thô mức phút trước (E0.1–E0.3) để biết dữ liệu khó ở đâu, rồi mới tiền xử lý (`01_cleaning`).
2. Tổng hợp theo giờ, EDA theo giờ trả lời RQ1, RQ2 (E0.4–E0.8).
3. Tạo đặc trưng, kiểm tra không rò rỉ tương lai.
4. Baseline (Naive t−1, Naive t−24, Linear Regression), rồi Random Forest, XGBoost, XGBoost tinh chỉnh bằng `GridSearchCV`.
5. Chọn cấu hình bằng `TimeSeriesSplit` 5 fold trong Train (12/2006–11/2009). Test (12/2009–11/2010) chỉ chấm một lần cho cấu hình đã chốt (EXP-018 → EXP-022), không chạy lại.
6. Phân tích sai số theo giờ, mùa, ngày thường và cuối tuần.

**Vì sao ghi log:** mỗi lần chạy notebook tạo một file log riêng có ngày giờ, tên người chạy và toàn bộ output console. Nhờ vậy mỗi con số trong báo cáo truy được về một lần chạy thật, và các lần chạy lại hay chạy lỗi vẫn để lại dấu vết. Log nằm trong `logs/<bước>_log/`, cùng tên bước với thư mục notebook.

## 3. Tài liệu ở đâu

| Tài liệu | Vị trí |
|---|---|
| Báo cáo | `report/Nhom11_DuBaoDienNang_GiuaKy.docx` |
| Báo cáo cuối kỳ chính thức (Google Doc `Nhom11_DuBaoDienNang_CuoiKy`) | https://docs.google.com/document/d/15f9aCTM4k6NHlXo_Y0gpuV5n2V2HTHjhSFXi7gDe7cg/edit?usp=sharing; khung gốc của Linh: `report/Nhom11_DuBaoDienNang_CuoiKy.docx` |
| Báo cáo nháp và phân công (Google Doc, cả nhóm viết chung, mỗi mục ghi tên người viết) | https://docs.google.com/document/d/15LA4AhhtX61zjF3UKVNQ3kUsRURhfJxwHvpAHNR5DNY/edit?usp=sharing |
| Slide | `slides/Slide_Nhom11-DuBaoDienNang.pdf` (cuối kỳ); `slides/Nhom11_DuBaoDienNang_GiuaKy.pptx` (giữa kỳ) |
| Demo Streamlit | `app/app.py` (Nhung, N5 → N16); cách chạy ở mục 6.2 |
| Hình, bảng tổng hợp cuối kỳ (PowerPoint, H18) | `slides/PowerPoint_tong_hop_hinh_bang_CK_Han.pptx`: mỗi trang một hình hoặc bảng, ghi file nguồn; phần của Linh: `slides/PowerPoint_tong_hop_hinh_bang_CK_Linh.pptx` |
| Sổ thí nghiệm (RQ, kế hoạch, kết quả có link W&B, so sánh, phân công, nguồn số liệu, nhật ký, kiểm tra chéo) | Google Sheet `So_thi_nghiem_DuBaoDienNang_Nhom11`: https://docs.google.com/spreadsheets/d/1RtQVZ9b1St0k87rLDhcY1LoY_NWXwgwrkXPh-efEFhY/edit?usp=sharing |
| Nhật ký thực nghiệm gốc (EXP-001 → EXP-025) | `logs/experiment_log.xlsx` |
| W&B | project `cuoi-ky-du-bao-dien-nang`: https://forge.coreweave.com/wandb/sgu-mayhoc-nhom11/cuoi-ky-du-bao-dien-nang; danh sách link `logs/wandb_links_experiment_log.csv` |
| Log từng lần chạy | `logs/<bước>_log/` |
| Kết quả từng thí nghiệm (bảng từng fold, đối chiếu) | `thi_nghiem/` |
| Bảng tổng kết mô hình | `tong_ket_mo_hinh/`; bảng cuối kỳ `tong_ket_mo_hinh/bang_tong_hop_CK.csv` (sinh bởi `99_tong_hop_Han`) |
| Nhật ký cá nhân | `nhat_ky/<Tên>.md` |
| Minh chứng | `evidence/` |
| Kết quả thí nghiệm, mô hình lớn (Google Drive) | `Nhom11_CuoiKy_KetQua`: https://drive.google.com/drive/folders/1AGQbArTcCdNnMmWiS23X4Wjw61JWDXlT?usp=drive_link (thư mục con đặt tên giống `notebooks/`) |
| Hình, bảng tổng hợp (Google Slides) | `Nhom11_CuoiKy_Hinh`: https://docs.google.com/presentation/d/1TfDbwqyN7x_2i9r1XlfEE9hwcJ2DJYENgE6I3fnfJhw |
| Phân công từng việc | GitHub Issues của repo, mỗi việc một issue, tên issue bắt đầu bằng mã việc (ví dụ `[L25]`); PR ghi `Closes #<số>` |
| Quy ước nhóm | `QUY_UOC_NHOM11.md` |
| Repo GitHub | https://github.com/SGU-MayHoc-Nhom11/Nhom11_DuBaoDienNang_GiuaKy |

## 4. Cây thư mục, người làm và commit

Mã commit ghi theo dạng `commit tạo → commit sửa gần nhất`. `Hân` = tên commit Cao Ngọc Hân / CaoNgocHan13 (tài khoản GitHub `miuca13`); `Nhung` = tên commit An Nhung (tài khoản `nguyenannhung9-afk`); `Linh` = tài khoản `L83y12`.

```text
data/                                     gom theo bước ngày 17/11 (c3bfb65), giống notebooks/ và logs/
  raw/                                    Hân – file ZIP gốc UCI (1a4db74, 30/10); bản .txt giải nén không đưa lên GitHub
  mo_ta_goc_data/                         Hân – raw_data_info.md, raw_describe.csv, raw_sample_10rows.csv (4ed6cb8, 31/10; src/mo_ta_goc_src/00_raw_info.py)
  processed/                              chỉ chứa dữ liệu đã xử lý
    hourly_clean.csv                      Hân – 34.588 giờ (bf2cddc, 01/11)
    features.csv                          Nhung – 26 đặc trưng + nhãn (6b71f24, 01/11)
  tien_xu_ly_data/                        Hân – output 01_cleaning: quality_control_table.csv/.md,
                                          missing_gaps_top10.csv, outlier_iqr_table.csv (bf2cddc, 01/11)
  eda_data/                               Hân
    eda_rq1_*.csv, eda_rq2_*.csv          EDA theo giờ (74a9949, 01/11)
    eda_00_*.csv/.txt, eda_E0.x_*         EDA E0.1–E0.8 (15b72c2 → 01dee4e, 13/11)
    eda_goi_y_nhan_xet.md                 (74a9949 → 01dee4e)
    phien_ban_cu/eda_nhan_xet_2026-11-01.md   ghi chú EDA cũ (9854fab, 01/11)
  mo_hinh_data/                           Nhung – feature_importance_train_models.csv,
                                          linear_regression_train_coefficients.csv (d08787e → 0ace656, 03/11; src/mo_hinh_src/day5_interpretation.py)
  phan_tich_sai_so_data/                  Linh – day6_*.csv (src/phan_tich_sai_so_src/day6_fold_diagnostics.py), bang_train_cv_test_rmse.csv (notebook 06) (a3dd4d7, 06/11)

notebooks/
  tien_xu_ly_notebooks/                   Hân
    01_cleaning.ipynb                     (7bdea77 → b8cad9c)
    phien_ban_cu/                         4 bản cũ 01_cleaning, Hân lấy từ lịch sử Git (c61916c, 14/11)
  eda_notebooks/                          Hân
    00_E0.1 … 00_E0.3                     EDA dữ liệu thô mức phút (15b72c2, f98c1a0 → 006d32b)
    02_E0.4 … 02_E0.8                     EDA theo giờ, RQ1, RQ2 (cdf1bfd → d6696d2)
    00_EDA_tong_hop_Han.ipynb, gop_eda.py bản gộp sinh bằng script (cdf1bfd → 006d32b)
    phien_ban_cu/                         02_eda các ngày 01/11, 07/11; bản gộp nháp 13/11 (f98c1a0)
  dac_trung_notebooks/                    Nhung
    03_features.ipynb                     (f45f593 → 24ede34; bật log 16/11)
    phien_ban_cu/                         5 bản cũ, Nhung lấy từ lịch sử Git (0b87c22, 15/11)
  baseline_notebooks/                     Linh
    04_naive_t1_Linh, 04_naive_t24_Linh,
    04_linear_regression_Linh             mỗi baseline một notebook, chỉ CV-Train (2c05bcf, 15/11)
    04_baseline.ipynb                     chỉ đọc bảng tổng hợp 3 baseline (8e5fc32 → 2c05bcf)
    phien_ban_cu/                         5 bản cũ 04_baseline + 04_baseline_v2_Linh + phien_ban_Linh.json (2c05bcf)
  mo_hinh_notebooks/                      Nhung
    05a_random_forest_mac_dinh_Nhung      (69bbff1, 15/11)
    05b_xgboost_mac_dinh_Nhung            (2978ed2, 15/11)
    05c_xgboost_gridsearch_Nhung          (a58fc3b, 15/11)
    05d_random_forest_tinh_chinh_Nhung    RF tinh chỉnh GridSearchCV 24 cấu hình, EXP-023 → 025 (9aca6cc, 7fa7bde; 17–18/11)
    05e_dac_trung_quan_trong_Nhung        độ quan trọng 3 mô hình đã lưu, hệ số LR; không huấn luyện, không Test (6beeef4, 18/11)
    05g_nen_lai_mo_hinh_Nhung             nén lại file RF mặc định (3bd5355, 17/11)
    05_models.ipynb                       bảng tổng hợp, chỉ đọc experiment_log.xlsx (916431e → 615eee2)
    phien_ban_cu/                         6 bản cũ 05_models, Nhung lấy từ lịch sử Git (65afdf6, 16/11)
  phan_tich_sai_so_notebooks/             Linh (Nhung sửa 03/11)
    06_phan_tich_sai_so.ipynb             (cdd5fb9 → 2c05bcf; từ 15/11 mặc định chỉ chạy CV-Train)
    phien_ban_cu/                         5 bản cũ, Linh lấy từ lịch sử Git (2c05bcf)
  nhap_wandb_notebooks/                   Hân
    07_nhap_wandb_experiment_log_Han      nhập EXP-001 → 025 lên W&B, không train lại (eaa3cd9 → 6bc970f)
  gom_cum_notebooks/                      Hân
    08a_kmeans_ho_so_ngay_Han             K-Means hồ sơ 24 giờ của ngày Train, chọn k theo Silhouette, PCA để vẽ (1c69ae2, 18/11)
    08b_sai_so_theo_kieu_ngay_Han         Sai số OOF CV-Train của 4 mô hình theo kiểu ngày của 08a (mở rộng, 20/11)
  tong_hop_notebooks/                     Hân
    99_tong_hop_Han                       chỉ đọc kết quả và log: bảng tổng hợp mọi thí nghiệm, kiểm tra notebook có log (H19, 19/11)

logs/
  experiment_log.xlsx                     Linh, Nhung – nhật ký thực nghiệm gốc (d2d7a08 → 6d66e84)
  day5_test_metrics.json                  Nhung – checkpoint Test một lần (d08787e → 0ace656)
  wandb_links_experiment_log.csv          Hân (706d191)
  tien_xu_ly_log/                         Hân – 01_cleaning (9a7cfb7)
  eda_log/                                Hân – E0.1 → E0.8 và bản gộp (13–14/11)
  dac_trung_log/                          Nhung – 03_features (24ede34, 16/11; lần 21:50 lỗi W&B, lần 22:47 chạy xong)
  baseline_log/                           Linh – 04_* (6d66e84, chạy 15/11)
  mo_hinh_log/                            Nhung – 05a, 05b, 05c (69bbff1, 2978ed2, a58fc3b)
  phan_tich_sai_so_log/                   Linh – 06 chế độ CV-Train (6d66e84, chạy 15/11)
  nhap_wandb_log/                         Hân – 07 (d6696d2, 706d191, 18/11)
  gom_cum_log/                            Hân – 08a, 08b, kèm wandb_links_08a_Han.csv, wandb_links_08b_Han.csv
  tong_hop_log/                           Hân – 99_tong_hop_Han (19/11)

src/                                      file dùng chung ở gốc; script riêng từng bước trong src/<bước>_src/
  features.py                             Nhung (41f81b0 → 74d5c5b)
  modeling.py, run_model_comparison.py,
  day5_test_evaluation.py                 Nhung (916431e/0ace656/d08787e → 74d5c5b)
  split.py, evaluate.py, log_utils.py,
  __init__.py                             Linh (915d244), Nhung sửa split.py, log_utils.py ngày 03, 05/11
  notebook_logging.py,
  execute_notebook_linh.py                Linh (2c05bcf, 15/11)
  mo_ta_goc_src/00_raw_info.py            Hân (30483f9)
  baseline_src/baseline_cv.py             Linh (2c05bcf, 15/11)
  mo_hinh_src/day5_interpretation.py,
    day5_pipeline_diagram.py              Nhung (916431e/0ace656/d08787e → 74d5c5b)
  phan_tich_sai_so_src/
    day6_fold_diagnostics.py              Linh (a3dd4d7 → 2c05bcf)
  tong_hop_src/tong_ket_mo_hinh_linh.py   Linh (fbbb1c9)
  tong_hop_src/kiem_tra_cheo_H25_Han.py   Hân – chạy lại 03, 05a–05e, 05_models trong worktree tạm, so với lần chạy gốc (H25, 20/11)

figures/                                  gom theo bước giống data/ (17/11)
  tien_xu_ly_figures/        01_*                  Hân – hình tiền xử lý
  eda_figures/               00_*, 02_*            Hân – hình EDA
  baseline_figures/          04_*                  Linh – baseline
  mo_hinh_figures/           05_*                  Nhung – importance, hệ số, pipeline (05_pipeline_ve_tay_Nhung vẽ tay, 18ef409)
                             05a_*, 05b_*, 05c_*   Nhung – RMSE từng fold, lưới cấu hình
                             05d_*                 Nhung – đường cong validation RF tinh chỉnh
  gom_cum_figures/           08a_*, 08b_*          Hân – chọn k, hồ sơ cụm, PCA; RMSE theo kiểu ngày
  phan_tich_sai_so_figures/
    test/                    06_*                  Linh – phân tích sai số trên Test (a3dd4d7, 06/11)
    cv_train/                06_*                  Linh – lượt CV-Train 15/11 (2c05bcf)

thi_nghiem/                               kết quả từng lần chạy, đặt đuôi theo thư mục cha (17/11)
  mo_hinh_thi_nghiem/
    05a_…_Nhung/, 05b_…_Nhung/, 05c_…_Nhung/   Nhung – bảng từng fold, so sánh với bản cũ
    05d_…_Nhung_261117-2341/, _261118-0011/    Nhung – lần chạy RF tinh chỉnh (CV-Train; lần 2 kèm Train/Test một lần)
  baseline_thi_nghiem/                    Linh – bảng từng fold, tóm tắt, đối chiếu với EXP-001/003/005
  gom_cum_thi_nghiem/08a_…_261118-1218/   Hân – bảng chọn k, tâm cụm, nhãn cụm từng ngày
  gom_cum_thi_nghiem/08b_…_261120-2218/   Hân – sai số theo kiểu ngày, theo fold, theo giờ; đối chiếu 06
  phan_tich_sai_so_thi_nghiem/06_…_Linh_261118-1646/, _261118-2324/   Linh – OOF CV-Train 6 mô hình (L11; c2f4f6e, 013de2e)
tong_ket_mo_hinh/                         Linh – bảng đọc từ experiment_log.xlsx (fbbb1c9); bang_tong_hop_CK.csv Hân (99_tong_hop_Han, 19/11)
data/tong_hop_data/                       Hân – 99_doi_chieu_thi_nghiem.csv, 99_kiem_tra_log_notebook.csv (19/11)
models/                                   Nhung – xgboost_best_train_cv.joblib (mô hình cuối, 0,15 MiB), random_forest_default_train_z9.joblib (49,0 MiB, 3bd5355), random_forest_tuned_train_z9.joblib (5,08 MiB, 7fa7bde)
app/app.py                                Nhung – demo Streamlit (7c1fa5e → e82352a)
nhat_ky/                                  Han.md (Hân), Nhung.md (Nhung)
evidence/                                 Hân – ảnh W&B và sổ thí nghiệm (fa43e98)
report/, slides/                          Linh (28f298c → fbbb1c9); slide do Hân tải lên 07/11 (00ce0b3), Linh đổi tên 15/11
QUY_UOC_NHOM11.md                         Linh, Nhung (ea2f390 → 0ace656)
requirements.txt                          Linh (d2d7a08 → 71808d3)
```

## 5. Bảng tổng hợp thí nghiệm

Số trong bảng chép từ log và sổ thí nghiệm, không tính lại.

| Mã | RQ | Chứng minh gì | Ai | Làm thế nào | Ngày | Notebook | Log | Kết quả chính |
|---|---|---|---|---|---|---|---|---|
| E0.1 | nền | Dữ liệu thô ghi thế nào | Hân | Đọc dạng chuỗi, đếm `?` và ô trống, kiểm trục thời gian | 13/11 | `eda_notebooks/00_E0.1_…` | `eda_log/2026-11-14_0000_00_E0.1_…` | 2.075.259 dòng × 9 cột; 25.979 dòng thiếu mỗi cột |
| E0.2 | nền | Thiếu ở đâu, bao lâu | Hân | Gom phút thiếu thành khoảng | 13/11 | `eda_notebooks/00_E0.2_…` | `eda_log/2026-11-14_0000_00_E0.2_…` | 71 khoảng thiếu, dài nhất 7.226 phút |
| E0.3 | nền | Phân bố, quan hệ các cột mức phút | Hân | Thống kê 7 biến, quan hệ P–V·I | 13/11 | `eda_notebooks/00_E0.3_…` | `eda_log/2026-11-14_0000_00_E0.3_…` | r(công suất, dòng điện) = 0,999 |
| PRE-01 | nền | Làm sạch, tổng hợp theo giờ | Hân | Giờ hợp lệ khi ≥ 30/60 phút, điền tiến tối đa 2 giờ | 01/11 | `tien_xu_ly_notebooks/01_cleaning` | `tien_xu_ly_log/2026-11-13_1940_01_cleaning.log` | 34.588 giờ, 431 giờ thiếu |
| E0.4 | RQ1 | Phân bố công suất theo giờ | Hân | Histogram | 01/11, tách 13/11 | `eda_notebooks/02_E0.4_…` | `eda_log/2026-11-14_0001_02_E0.4_…` | Skew 1,30 |
| E0.5 | RQ1 | Theo giờ, thứ | Hân | Trung bình, heatmap thứ × giờ | 01/11, tách 13/11 | `eda_notebooks/02_E0.5_…` | `eda_log/2026-11-14_0001_02_E0.5_…` | Cao nhất 20h (1,899 kW), cuối tuần cao hơn 19,2% |
| E0.6 | RQ1 | Theo tháng, mùa, năm | Hân | Trung bình theo nhóm | 01/11, tách 13/11 | `eda_notebooks/02_E0.6_…` | `eda_log/2026-11-14_0001_02_E0.6_…` | Đông 1,418 kW, Hè 0,727 kW |
| E0.7 | RQ1 | Chu kỳ, công tơ phụ | Hân | ACF trễ 1–200 giờ | 01/11, tách 13/11 | `eda_notebooks/02_E0.7_…` | `eda_log/2026-11-14_0001_02_E0.7_…` | ACF 1h 0,713; 24h 0,436; 168h 0,461 |
| E0.8 | RQ2 | Tương quan các biến | Hân | Pearson, Spearman, tương quan trễ | 01/11, tách 13/11 | `eda_notebooks/02_E0.8_…` | `eda_log/2026-11-14_0002_02_E0.8_…` | Global_intensity 0,999 cùng giờ, 0,714 trễ 1 giờ |
| FE | RQ3 | 26 đặc trưng, không rò rỉ | Nhung | `make_supervised_features`, `assert_no_future_leakage` | 30/10–07/11, chạy lại 16/11 | `dac_trung_notebooks/03_features` | `dac_trung_log/2026-11-16_2247_03_features.log` | 34.588 × 27; Leakage assertion PASSED; Train 25.545 / Test 8.272 |
| SPLIT, EVAL | RQ3 | Chia theo nhãn `t+1`, hàm đánh giá chung | Linh | `src/split.py`, `src/evaluate.py` | 02/11 | – | – | Train 12/2006–11/2009, Test 12/2009–11/2010 |
| EXP-001 → 006 | RQ3 | Baseline | Linh | Naive t−1, Naive t−24, LR; CV-Train và Train | 01/11; tách notebook 15/11 | `baseline_notebooks/04_*_Linh` | `baseline_log/` | RMSE CV-Train: Naive t−1 0,6841; Naive t−24 0,9414; LR 0,5933 (chạy lại 15/11 lệch 0,0000) |
| EXP-011 → 013 | RQ3 | RF, XGBoost mặc định, XGBoost tinh chỉnh | Nhung | TimeSeriesSplit 5 fold; GridSearchCV 8 cấu hình | 03/11; tách notebook 15/11 | `mo_hinh_notebooks/05a`, `05b`, `05c` | `mo_hinh_log/` | RMSE CV-Train: RF 0,5573; XGB mặc định 0,5814; XGB tối ưu 0,5294 |
| EXP-015 → 017 | RQ3 | Sai số trên Train (xét overfitting) | Nhung | Fit toàn Train | 03/11 | `src/run_model_comparison.py` | `logs/experiment_log.xlsx` | RMSE Train: RF 0,1999; XGB mặc định 0,3453; XGB tối ưu 0,4697 |
| EXP-018 → 022 | RQ3 | Test một lần | Nhung | Cấu hình đã chốt bằng CV-Train | 03/11 | `src/run_model_comparison.py` | `logs/experiment_log.xlsx`, `logs/day5_test_metrics.json` | RMSE Test: Naive t−1 0,6282; LR 0,5471; RF 0,4841; XGB tối ưu 0,4750 |
| EXP-023 → 025 | RQ3 | Tinh chỉnh Random Forest | Nhung | GridSearchCV 24 cấu hình, TimeSeriesSplit 5 fold; chấm Test một lần sau khi chốt mô hình cuối | 17–18/11 | `mo_hinh_notebooks/05d_…` | `mo_hinh_log/2026-11-18_0000_05d_…` | RMSE CV-Train 0,5370 (max_depth 12, max_features 0.5, min_samples_leaf 5); Train 0,4144; Test 0,4781 |
| CHOT | RQ3 | Chọn mô hình cuối | Nhung, Hân ghi biên bản | Chỉ theo RMSE CV-Train | 17/11 | – | `evidence/bien_ban_hop_2026-11-17.md` | XGBoost tối ưu (0,5294 < RF tinh chỉnh 0,5370) |
| 08a | RQ1 | Các ngày có rơi vào vài kiểu ngày điển hình không | Hân | K-Means trên hồ sơ 24 giờ của 1.068 ngày Train, chọn k theo Silhouette, PCA để vẽ | 18/11 | `gom_cum_notebooks/08a_…` | `gom_cum_log/2026-11-18_1218_08a_…` | k = 2 (Silhouette 0,2348): ngày dùng ít 20,20 kWh, ngày dùng nhiều 36,45 kWh (mùa đông, cuối tuần) |
| 08b | RQ3 | Mô hình sai nhiều hơn ở kiểu ngày nào | Hân | Dự báo OOF CV-Train (giống 06, khớp EXP-013) gắn với kiểu ngày của 08a; không dùng Test | 20/11 | `gom_cum_notebooks/08b_…` | `gom_cum_log/2026-11-20_2217_08b_…` | XGBoost tối ưu: ngày dùng ít 0,457 kW, ngày dùng nhiều 0,651 kW (5/5 fold); RMSE tương đối 0,54 so với 0,44; hơn Naive t-1 ở mọi kiểu ngày |
| 99 | – | Tổng hợp, kiểm tra notebook có log | Hân | Chỉ đọc experiment_log.xlsx, thi_nghiem/, notebook và log | 19/11 | `tong_hop_notebooks/99_tong_hop_Han` | `tong_hop_log/` | 7/7 thư mục lần chạy khớp log; mô hình cuối có RMSE CV-Train thấp nhất |
| EXP-007 → 010 | – | Số cũ trên tập 25.788 dòng | Nhung | – | 02/11 | – | `logs/experiment_log.xlsx` | Không dùng cho kết quả chính |
| IMP | RQ3 | Đặc trưng quan trọng | Nhung | Impurity RF, gain XGB, hệ số LR, trên Train | 03–04/11 | `src/mo_hinh_src/day5_interpretation.py` | – | Global_intensity_at_t: RF 0,472, XGB 0,599 |
| ERR | RQ3 | Mô hình sai ở đâu trên Test | Linh | Tính lại từ mô hình đã lưu, không train lại | 02–07/11 | `phan_tich_sai_so_notebooks/phien_ban_cu/06_…` | – | RMSE tính lại khớp EXP-018 → 022 |
| FOLD | RQ3 | Chênh lệch ổn định qua fold không | Linh | So sánh cặp theo 5 fold | 06/11 | `src/phan_tich_sai_so_src/day6_fold_diagnostics.py` | – | XGB tối ưu thấp hơn Naive t−1 ở 5/5 fold |

## 6. Cách chạy lại

### 6.1 Cài đặt

Dùng môi trường ảo riêng: `requirements.txt` ghim cứng phiên bản (`pandas==2.3.3`, `scikit-learn==1.7.2`, `xgboost==3.4.1`…), cài thẳng vào môi trường chung (ví dụ `base` của conda) sẽ hạ hoặc nâng các gói đang có. Mỗi lệnh một dòng, không chép phần chú thích vào terminal.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows: thay dòng thứ hai bằng `.\.venv\Scripts\Activate.ps1`.

Giải nén `data/raw/individual+household+electric+power+consumption.zip` vào `data/raw/` trước. Chạy theo thứ tự, mỗi notebook bấm Restart + Run All (hoặc `jupyter nbconvert --to notebook --execute --inplace <notebook>`):

| Bước | Notebook |
|---|---|
| 0 | `notebooks/eda_notebooks/00_E0.1` → `00_E0.3` |
| 1 | `notebooks/tien_xu_ly_notebooks/01_cleaning.ipynb` |
| 2 | `notebooks/eda_notebooks/02_E0.4` → `02_E0.8` (bản gộp: `00_EDA_tong_hop_Han.ipynb`) |
| 3 | `notebooks/dac_trung_notebooks/03_features.ipynb` |
| 4 | `notebooks/baseline_notebooks/04_naive_t1_Linh`, `04_naive_t24_Linh`, `04_linear_regression_Linh`, rồi `04_baseline` |
| 5 | `notebooks/mo_hinh_notebooks/05a`, `05b`, `05c`, `05d` (ô chấm Test tự bỏ qua vì EXP-025 đã có), `05e`, rồi `05_models` |
| 6 | `notebooks/phan_tich_sai_so_notebooks/06_phan_tich_sai_so.ipynb` |
| 8 | `notebooks/gom_cum_notebooks/08a_kmeans_ho_so_ngay_Han.ipynb` (chỉ dùng ngày Train) |
| 8b | `notebooks/gom_cum_notebooks/08b_sai_so_theo_kieu_ngay_Han.ipynb` (sau 08a và 06; chạy bằng kernel `.venv`) |
| 99 | `notebooks/tong_hop_notebooks/99_tong_hop_Han.ipynb` (chỉ đọc kết quả, chạy cuối cùng) |

**Không chạy lại Test.** Test đã chấm một lần ngày 03/11 (EXP-018 → 022); RF tinh chỉnh chấm một lần ngày 18/11 (EXP-025) sau khi đã chốt mô hình cuối. Không chạy `python -m src.run_model_comparison` chỉ để xem lại kết quả.

Mỗi lần chạy notebook tạo một file `logs/<bước>_log/<năm-tháng-ngày>_<giờphút>_<tên notebook>.log` (ô log PL1 bản 2 ở đầu notebook).

### 6.2 Chạy demo

Demo chỉ nạp mô hình cuối `models/xgboost_best_train_cv.joblib` và đọc `data/processed/features.csv`, `hourly_clean.csv`; không huấn luyện, không chấm Test. Trong môi trường ở mục 6.1:

```bash
python -m streamlit run app/app.py
```

Trình duyệt mở `http://localhost:8501`. Chọn ngày và giờ t để xem dự báo công suất giờ t+1 và biểu đồ 24 giờ trước; chế độ "Nhập mức tiêu thụ gần đây" cho nhập công suất 3 giờ gần nhất để xem dự báo giả định. Giờ thuộc khoảng thiếu dữ liệu (ví dụ 17–22/08/2010) báo "Không có dữ liệu để dự báo".

### 6.3 Kiểm tra chéo

Người kiểm tra chạy lại notebook của người khác trên máy mình từ `main` mới nhất, không commit notebook của người khác; log để trong `logs/<bước>_log/kiem_tra_cheo/` với đuôi `_KT_<Tên>`, nhận xét ghi ở tab Kiểm tra chéo của sổ thí nghiệm. Ví dụ `src/tong_hop_src/kiem_tra_cheo_H25_Han.py` chạy lại 03, 05a–05e, 05_models trong một git worktree tạm và ghi bảng so sánh `logs/mo_hinh_log/kiem_tra_cheo/H25_so_sanh_KT_Han.csv`.

## 7. Nguồn dữ liệu

- *Individual Household Electric Power Consumption* – Hebrail & Bérard (2012), UCI Machine Learning Repository. DOI `10.24432/C58K54`, giấy phép CC BY 4.0. Hân tải ngày 30/10/2026.
- ZIP trong `data/raw/` (19,68 MB), SHA-256 `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`. Giải nén ra `household_power_consumption.txt` (126,80 MB, không đưa lên GitHub), SHA-256 `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7`.
- 2.075.259 dòng, 9 cột, mỗi phút từ 16/12/2006 17:24 đến 26/11/2010 21:02. Xem `data/mo_ta_goc_data/raw_data_info.md`.

## 8. Nguồn hỗ trợ

| Thành viên | Công cụ | Dùng vào việc gì |
|---|---|---|
| Hân | Claude | Viết code notebook 08b, notebook 99_tong_hop và script kiểm tra chéo H25 (Hân chạy, kiểm tra số); chạy hộ 01_cleaning, 99 và đối chiếu E0.4–E0.8 ngày 19/11 trên máy ảo (không có Jupyter nên chạy từng ô bằng script); PowerPoint tổng hợp hình bảng; đối chiếu số trong báo cáo với log; xuất git log; sửa README; tải file kết quả lên Drive; rà và ghi sổ thí nghiệm; rà số liệu phần báo cáo của Linh |
| Nhung | Claude | Viết code demo `app/app.py` (N5, N13, N16), code ban đầu 05a–05c và các ô log mới của 03_features theo yêu cầu, Nhung chạy thử và kiểm tra; dựng bố cục sơ đồ pipeline trên draw.io; chạy lệnh lấy bản cũ 05_models; so log và soạn nháp nhận xét khi kiểm tra chéo; soạn nội dung slide, thao tác Canva |
| Linh | (Linh bổ sung) | |

- Claude, ChatGPT, Gemini và NotebookLM được dùng hỗ trợ trình bày, rà soát câu chữ, tra cứu cú pháp và khái niệm, tóm tắt tài liệu, và kiểm tra chéo tính nhất quán giữa báo cáo, mã nguồn và Experiment Log.
- Toàn bộ số liệu do mã nguồn nhóm tính, AI không tạo dữ liệu hay kết quả thực nghiệm.
- Nội dung được kiểm tra lại và người thực hiện chịu trách nhiệm về phần mình nộp.

## 9. Tài liệu tham khảo

Danh sách tạm, gom từ phần viết của 3 người; Linh chốt kiểu trích dẫn và danh sách cuối ở L18.

- Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *Proceedings of the 18th ACM-SIAM Symposium on Discrete Algorithms*, 1027–1035.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of KDD 2016*, 785–794. https://doi.org/10.1145/2939672.2939785
- Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 1(2), 224–227.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
- Gasparin, A., Lukovic, S., & Alippi, C. (2019). Deep learning for time series forecasting: The electric load case. arXiv:1907.09207. https://arxiv.org/abs/1907.09207
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
- Hebrail, G., & Berard, A. (2012). Individual Household Electric Power Consumption [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218.
- Kong, W., Dong, Z. Y., Jia, Y., Hill, D. J., Xu, Y., & Zhang, Y. (2019). Short-term residential load forecasting based on LSTM recurrent neural network. *IEEE Transactions on Smart Grid*, 10(1), 841–851. https://doi.org/10.1109/TSG.2017.2753802
- Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137.
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the 5th Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281–297.
- Marino, D. L., Amarasinghe, K., & Manic, M. (2016). Building energy load forecasting using deep neural networks. *IECON 2016*. https://doi.org/10.1109/IECON.2016.7793413
- Mocanu, E., Nguyen, P. H., Gibescu, M., & Kling, W. L. (2016). Deep learning for estimating building energy consumption. *Sustainable Energy, Grids and Networks*, 6, 91–99. https://doi.org/10.1016/j.segan.2016.02.005
- Oprea, S. V., & Bâra, A. (2019). Machine learning algorithms for short-term load forecast in residential buildings using smart meters, sensors and big data solutions. *IEEE Access*, 7, 177874–177889. https://doi.org/10.1109/ACCESS.2019.2958383
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
- Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). Bias in random forest variable importance measures: Illustrations, sources and a solution. *BMC Bioinformatics*, 8, 25.
