## 13/11/2026
- Làm: Cài Git for Windows 2.56.1 (Git Bash) để chạy lệnh Git trên máy. Chuyển repo cuối kỳ sang nhánh Nhung (git fetch origin, git switch Nhung, git pull). Tạo file nhật ký cá nhân này.
- Sửa: Chưa sửa file nào của đề tài cuối kỳ trong ngày.
- Output: Nhánh Nhung theo dõi origin/Nhung, git pull báo "Already up to date". Chưa có file log.
## 15/11/2026
- Làm: Vẽ lại Hình 5.1 (sơ đồ pipeline) trên draw.io thay cho hình cũ sinh bằng code. Hình gồm 6 bước giống Bảng 5.1, 2 ô EDA của Hân (00_E0.1–E0.3, 02_E0.4–E0.8) nối nét đứt vào bước 1, 2, và ô kiểm soát rò rỉ dữ liệu. Claude thao tác dựng bố cục và chữ theo Bảng 5.1, mình phối màu, sửa chữ ô 1 và đối chiếu nội dung với code (src/split.py, src/features.py, src/modeling.py, 01_cleaning.ipynb). Commit 18ef409.
- Sửa: Hình cũ figures/05_pipeline_overview.png và src/day5_pipeline_diagram.py giữ nguyên, không xoá. Lần xuất PNG đầu lưu nhầm vào Downloads, đã chuyển vào figures/ trước khi commit.
- Output: figures/05_pipeline_ve_tay_Nhung.drawio (11 KB), figures/05_pipeline_ve_tay_Nhung.png (1,36 MB, xuất 200%). Các số trên hình: 25.545 / 8.272 dòng, 168 dòng, mốc 01/12/2009 00:00 lấy từ logs/day5_test_metrics.json.
