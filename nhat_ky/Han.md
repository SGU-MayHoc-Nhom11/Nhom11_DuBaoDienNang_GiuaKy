# Nhật ký – Cao Ngọc Hân (Cuối kỳ – Dự báo điện năng)

Tạo file ngày 14/11/2026; mục 13/11 ghi bù theo lịch sử commit và file log.

## 13/11/2026
- Làm:
  - Chuyển `02_eda` và các bản trước vào `notebooks/eda/phien_ban_cu/` bằng git mv (commit `f98c1a0`).
  - Viết 3 notebook EDA dữ liệu thô (chạy trước `01_cleaning`): E0.1 cách ghi dữ liệu và trục thời gian, E0.2 khoảng thiếu, E0.3 phân bố và quan hệ các cột ở mức phút (commit `15b72c2`, `77b73dc`, `ac41623`).
  - Sửa `02_eda` thành 5 notebook E0.4–E0.8, thêm script `gop_eda.py` và bản gộp `00_EDA_tong_hop_Han.ipynb` (commit `cdf1bfd`, `4025336`, `3833137`, `3dc70b7`, `93e7086`, `01dee4e`).
  - Thêm ô ghi log cho `01_cleaning`, bỏ mục 10, chạy lại tiền xử lý (commit `9a7cfb7`).
  - Báo cáo Word/Doc: sắp lại chương 4 theo thứ tự 4.1 EDA dữ liệu gốc → 4.2 khó khăn → cách xử lý (bảng 9 dòng) → 4.3 tiền xử lý → 4.4 EDA theo giờ (RQ1, RQ2) → 4.5 tạo đặc trưng.
- Sửa:
  - Chạy lại E0.1–E0.3 và E0.8 vì lần trước đóng tab VS Code chưa lưu output (commit `0dcd35f`, `5c8d5fd`, `84d20b1`, `01d5f29`); chạy lại bản gộp (commit `d136fd4`).
  - Gom log EDA vào `logs/eda_log/`, sửa ô ghi log cho lần chạy sau (commit `44b69dd`).
  - Đổi ô ghi log sang mẫu PL1 bản 2 (VS Code treo với ipykernel 7, Nhung phát hiện); ghi nhật ký có mã commit; cập nhật README (commit `b8cad9c`).
- Output: `data/eda_00_kho_khan_xu_ly.csv` (9 khó khăn dữ liệu); `data/processed/hourly_clean.csv` không đổi sau khi chạy lại `01_cleaning`.
- File log: `logs/2026-11-13_1940_01_cleaning.log`; `logs/eda_log/` các file ngày 13/11 (lần chạy 19:28–20:16).

## 14/11/2026
- Làm:
  - Thêm ô W&B cho 8 notebook EDA và notebook `07_nhap_wandb_experiment_log_Han.ipynb` nhập 21 dòng EXP-001→EXP-022 từ `logs/experiment_log.xlsx` lên W&B project `cuoi-ky-du-bao-dien-nang` (không train lại, không chạy lại Test); lưu link ở `logs/wandb_links_experiment_log.csv` (commit `eaa3cd9`, `d6696d2`, `706d191`, `bb532ed`).
  - Tạo sổ thí nghiệm Google Sheet `So_thi_nghiem_CuoiKy_Nhom11` (tab RQ, Kế hoạch, Chiến lược, Kết quả có link W&B, So sánh, Chi tiết, Phân công).
  - Tạo thư mục `evidence/` với ảnh chụp trang W&B và sổ thí nghiệm (commit `fa43e98`, `5847ff3`).
  - Viết 7 ô "Nhận xét" trong E0.1–E0.3, sinh lại và chạy lại bản gộp (commit `006d32b`).
  - Lấy 4 bản cũ của `01_cleaning` từ lịch sử Git vào `notebooks/phien_ban_cu/` (commit `c61916c`).
- Sửa:
  - Gỡ thư mục tạm `wandb/` đã commit nhầm ở `d6696d2`, thêm `wandb/` vào `.gitignore` (commit `719bd54`).
  - Nhận xét E0.2: sửa câu về cách xử lý khoảng thiếu cho khớp `01_cleaning` (điền tiến tối đa 2 giờ cho đầu vào, không điền nhãn, không nội suy).
  - Commit lại các hình `figures/02_*.svg` sinh lại khi chạy lại E0.4–E0.8 (commit `994b05d`).
- Output: 8 run EDA + 21 run EXP trên W&B; bản gộp EDA chạy hết, không ô nào lỗi.
- File log: `logs/2026-11-14_0002/0006/0007_07_nhap_wandb_experiment_log_Han.log`; `logs/eda_log/2026-11-14_0000…0002_*` (lần chạy có W&B); `logs/eda_log/2026-11-14_0141_00_EDA_tong_hop_Han.log`.

## 17/11/2026 (ngày 1 phân công CK – xong code)
- Làm:
  - H6 gom thư mục theo mục 8 của phân công CK: `notebooks/`, `logs/`, `data/`, `figures/`, `thi_nghiem/` đặt đuôi theo bước; script riêng vào `src/<bước>_src/`; sửa đường dẫn, không chạy lại, không đổi output (commit `36a1782`, `c3bfb65`, `42fb044`, `2f90eca`, `ff127de`).
  - H7 README: bảng thành viên có GitHub cá nhân, link Drive kết quả, Google Slides hình chung, GitHub Issues (commit `09313d0`, `cda2a38`, `fa6458e`, `6e68664`).
  - Bỏ bảng nguồn số liệu tự sinh 544 dòng để Linh điền lại tay vào sổ (commit `7b4d827`).
  - N7: trả `00_EDA_tong_hop_Han`, `01_cleaning` về bản của Hân, log kiểm tra chéo của Nhung chuyển vào `kiem_tra_cheo/` (commit `ed39aad`).
  - H8 biên bản họp 17/11 bản nháp (commit `bd7117c`); H5 ô log `05_models` lấy tên từ `git config` (commit `42c54d8`).
  - H9 kiểm tra chéo 04a–04c của Linh trên máy Hân, log `_KT_Han`, bảng so từng fold (commit `9e3d99f`).
  - H10 git log ngày 17/11, đếm commit từng người (commit `aec7b93`, sửa `229e53e`).
- File log: `logs/baseline_log/kiem_tra_cheo/2026-11-17_2329_*_KT_Han.log`; `evidence/git_log/git_log_2026-11-17.txt`.

## 18/11/2026 (ngày 2 phân công CK – viết phần mình)
- Làm:
  - H8 biên bản mục 3 (mô hình cuối XGBoost tối ưu theo RMSE CV-Train), quy ước C14; H5 `05_models` có EXP-023–025; N4 nhập EXP-023–025 (05d của Nhung) lên W&B thay Nhung (commit `22f862d`, `6bc970f`, `82f0b71`).
  - H11, H12: `08a_kmeans_ho_so_ngay_Han.ipynb` gom cụm hồ sơ 24 giờ của 1.068 ngày Train đủ 24 giờ, chọn k = 2 theo Silhouette (0,2348), PCA để vẽ, mô tả cụm; ghi run W&B `rxiz5mkb` (commit `1c69ae2`, `3bfa394`).
  - H13, H14, H15, C12: nháp báo cáo mục 1.1, 2.7, 3.1–3.4, 4.1–4.3, tải về `report/nhap/Han_2026-11-18.docx` (commit `8adc5e3`).
- Output: `thi_nghiem/gom_cum_thi_nghiem/08a_kmeans_ho_so_ngay_Han_261118-1218/`; `figures/gom_cum_figures/08a_*`; `logs/gom_cum_log/wandb_links_08a_Han.csv`.
- File log: `logs/gom_cum_log/2026-11-18_1218_08a_kmeans_ho_so_ngay_Han.log`; `logs/mo_hinh_log/2026-11-18_1200_05_models.log`, `2026-11-18_1205_05_models.log`.
- C4: PR nhánh Han vào main là PR #112, Nhung gộp lúc 21:49 (c1d5694). H17 git log 18/11 xuất bù ngày 19/11.

## 19/11/2026 (ngày 3 phân công CK – gộp, slide, poster, demo)
- Làm:
  - H17 (tồn ngày 18): xuất bù `evidence/git_log/git_log_2026-11-18.txt` theo giờ Việt Nam, đếm commit từng người (Hân 9, Nhung 11, Linh 4; bản xuất lúc 19:41 thiếu commit của Linh, Nhung vì máy chưa fetch, đã xuất lại lúc 20:34); ghi nhật ký 17/11, 18/11 vào file này.
  - H19: `notebooks/tong_hop_notebooks/99_tong_hop_Han.ipynb` chỉ đọc `experiment_log.xlsx`, `thi_nghiem/`, notebook và log. Ra `tong_ket_mo_hinh/bang_tong_hop_CK.csv` (7 mô hình × CV-Train/Train/Test), `data/tong_hop_data/99_doi_chieu_thi_nghiem.csv` (7/7 thư mục lần chạy khớp log, 05a–05c dùng lần chạy N23), `data/tong_hop_data/99_kiem_tra_log_notebook.csv` (22/25 notebook đạt; 3 notebook có ô chưa chạy: `04_linear_regression_Linh`, `04_naive_t24_Linh`, `05g_nen_lai_mo_hinh_Nhung`); thêm phần 05e; thư mục lần chạy 06 (L11) chưa có trong repo. Chạy lại lúc 20:33 sau khi kéo main `cdf6a2b`.
  - H18: PowerPoint tổng hợp hình, bảng 44 trang (33 hình, 5 bảng), mỗi trang ghi file nguồn (961b65f); Hân sửa và đổi tên thành `slides/Tong_Hop_Hinh&Bang_Han.pptx` (244b169, cdf6a2b). Chưa có hình 05e (N8) và demo (N16).
  - H22 (một phần): README thêm 05d, 08a, 99, EXP-023 → 025, mô hình cuối, thứ tự chạy mới. Còn chờ N16 (cách chạy demo), L16 (bảng thành viên %), L18 (tài liệu tham khảo).
  - Bổ sung phân công giữa kỳ Ngày 2: `01_cleaning` lấy tên người chạy từ `git config`, bảng kiểm soát chất lượng tách 2 kiểu ghi thiếu (6 cột `?`, `Sub_metering_3` để trống) và thêm min/max, lưu thêm `.svg`; chạy lại, `hourly_clean.csv` không đổi (sha256 `89deffb7…a0e`). Đối chiếu E0.4–E0.8: 10/10 bảng `data/eda_data/` giống từng byte.
- File log: `logs/tong_hop_log/2026-11-24_1805_99_tong_hop_Han.log`, `logs/tien_xu_ly_log/2026-11-24_1805_01_cleaning.log`, `logs/eda_log/2026-11-24_1746_02_E0.4-E0.8_doi_chieu_Han.log` (Hân chạy lại 99, 01_cleaning và đối chiếu E0.4–E0.8 ngày 24/11, thay các lần chạy 19/11; số liệu giống).
- Ghi chú: các lần chạy ngày 19/11 (01_cleaning, 99, đối chiếu E0.4–E0.8) không có Jupyter nên chạy lần lượt từng ô bằng script.
- Chưa làm được: H20 (tab CuoiKy trong Sheet), H21 (xuất sổ thí nghiệm .xlsx, ảnh GitHub Contributors) cần Hân mở Google Sheet và GitHub; H23 chờ N16; H24 cuối ngày sau khi gộp PR.

## 20/11/2026 (ngày 4 phân công CK – kiểm tra chéo, README, hạn nội bộ)
- Làm:
  - H25 kiểm tra chéo phần Nhung: `src/tong_hop_src/kiem_tra_cheo_H25_Han.py` lấy `origin/main` (`c422d36`) ra một worktree riêng, chạy lại `03_features`, `05a`–`05e`, `05_models` trên máy Hân (cùng phiên bản numpy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2 với `config.json` của Nhung), xong xoá worktree, repo chính không đổi. Kết quả `logs/mo_hinh_log/kiem_tra_cheo/H25_so_sanh_KT_Han.csv`:
    - 7/7 notebook chạy không lỗi (khoảng 6 phút).
    - 05b, 05c: RMSE Train, Valid trùng hoàn toàn (Valid 0,5814; 0,5294 khớp EXP-012, EXP-013).
    - 05a: Valid 0,557298 → 0,557589 (lệch 0,0003 kW); 05d: Valid 0,536984 → 0,537006 (lệch 0,00003 kW). Lệch ở chữ số thứ 4 trở đi, không đổi thứ hạng mô hình.
    - 05e: độ quan trọng lệch tối đa 0,0006, do 05d chạy trước đã lưu đè `random_forest_tuned_train_z9.joblib` trong worktree.
    - `logs/experiment_log.xlsx`, `xgboost_best_train_cv.joblib`, RF mặc định không đổi → không chấm lại Test.
    - `features.csv` khác MD5 (`b5151eb1…` → `6dbc211e…`) nhưng số dòng, số cột, tập Train/Test (25.545 / 8.272), leakage PASSED đều giống; file trong repo không phải CRLF nên không do xuống dòng; có thể khác ở cách ghi số thực giữa hai máy. Không commit file mới.
  - Góp ý cho Nhung: ô log trong 03, 05a–05e ghi cứng "người chạy: Nhung", log kiểm tra chéo cũng ra tên Nhung; nên lấy từ `git config user.name` như `05_models`.
  - H24: `evidence/git_log/git_log_2026-11-19.txt` (Hân 12 commit thường + 6 merge, Linh 5, Nhung 3; 26 commit).
  - H27: README bản cuối: cài đặt (venv, phiên bản ghim), chạy demo (`python -m streamlit run app/app.py`), kiểm tra chéo, nguồn hỗ trợ, tài liệu tham khảo, mô tả `models/`. Còn chờ tỷ lệ đóng góp (biên bản H8 mục 4), nguồn hỗ trợ của Linh, link video demo (N17).
  - Mở rộng (điểm cộng): `08b_sai_so_theo_kieu_ngay_Han.ipynb` – sai số OOF CV-Train của 4 mô hình theo kiểu ngày K-Means (08a). Khớp 06 (XGBoost 0,5294, lệch 0). XGBoost tối ưu: RMSE ngày dùng ít 0,457 kW, ngày dùng nhiều 0,651 kW (cao hơn 1,42 lần, đúng 5/5 fold; cụm 2 chiếm 34,7% số giờ nhưng 51,8% tổng bình phương sai số); RMSE tương đối lại thấp hơn ở ngày dùng nhiều (0,44 so với 0,54); hơn Naive t-1 ở 10/10 cặp (fold, kiểu ngày). Không dùng Test. Lần chạy 22:16 lỗi do nbconvert dùng kernel miniconda (thiếu xgboost), chạy lại 22:17 bằng kernel `.venv`; W&B `jlww6kwg`.
- File log: `logs/dac_trung_log/kiem_tra_cheo/2026-11-20_0925_03_features_KT_Han.log`; `logs/mo_hinh_log/kiem_tra_cheo/2026-11-20_09*_KT_Han.log` (6 file).
- C14: đã tải 7 log `_KT_Han` và `H25_so_sanh_KT_Han.csv` lên Drive (thư mục con `dac_trung`, `mo_hinh`).
- Ghi chú: Hân chạy script H25 trên máy mình trong `.venv`.

## 21/11/2026 (ngày 5 phân công CK – gõ báo cáo)
- Làm:
  - Gõ báo cáo cuối kỳ (phần của Hân).

## 23/11/2026 (ngày 6 phân công CK – gõ báo cáo, đưa file lên Drive)
- Làm:
  - Gõ báo cáo cuối kỳ (phần của Hân).
  - Tải lên Drive thư mục `Nhom11_CuoiKy_KetQua` 45 file của Hân: 3 notebook (`00_EDA_tong_hop_Han`, `99_tong_hop_Han`, `08b_sai_so_theo_kieu_ngay_Han`), 24 CSV/MD EDA (`data/eda_data/`), 13 PNG EDA (`figures/eda_figures/`), 5 PNG 08a (`figures/gom_cum_figures/`); tải slide `PowerPoint_tong_hop_hinh_bang_CK_Han.pptx` lên thư mục gốc Drive.
  - Đưa slide `PowerPoint_tong_hop_hinh_bang_CK_Han.pptx` lên main qua web (17a9505), xoá bản cũ `Tong_Hop_Hinh&Bang_Han.pptx` (ca582ad); gộp PR #123 (Linh), #124 (Nhung).

## 24/11/2026 (ngày 7 – hoàn thiện, rà soát)
- Làm:
  - Đưa slide cuối kỳ PDF lên main (`slides/Slide_Nhom11-DuBaoDienNang.pdf`); README sửa link báo cáo cuối kỳ chính thức, thêm báo cáo nháp và phân công, link repo, tên file PowerPoint tổng hợp hình bảng, slide cuối kỳ; cập nhật README mục 8.
  - C14: tải bù 41 file lên Drive (01_cleaning và bảng, hình tiền xử lý; 8 notebook E0; 08a notebook; thư mục lần chạy 08b và log, hình 08b; 3 log 99; notebook, log 07 và wandb_links; log 06; `Han_2026-11-18.docx`).
  - Chạy lại 06_phan_tich_sai_so lúc 14:49 (chỉ CV-Train, không nạp Test).
  - Chạy lại đối chiếu E0.4–E0.8 bằng `src/eda_src/doi_chieu_E04_E08_Han.py` lúc 17:46: 5 notebook chạy không lỗi, 10/10 bảng RQ1, RQ2 giống hệt bản đã commit; log `logs/eda_log/2026-11-24_1746_02_E0.4-E0.8_doi_chieu_Han.log` thay log 19/11.
  - Chạy lại 01_cleaning (18:05): số liệu và `hourly_clean.csv` không đổi; chạy lại 99_tong_hop_Han (18:05): 26/26 notebook đạt, 7/7 thư mục lần chạy khớp log.
  - Rà và sửa sổ thí nghiệm (trừ tab Nguồn số liệu).
