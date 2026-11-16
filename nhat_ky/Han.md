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
