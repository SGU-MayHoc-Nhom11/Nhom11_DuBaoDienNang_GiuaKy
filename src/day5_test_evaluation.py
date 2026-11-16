# Tác giả: An Nhung (Nhung)
# Ngày tạo: 03/11/2026 (commit d08787e)
# Mục đích: Điểm chạy cũ cho phần đánh giá Test ngày 5. Từ 03/11/2026 chỉ gọi lại
#           run_experiment() trong src/run_model_comparison.py (giữ để lệnh cũ vẫn chạy).
# Lịch sử sửa:
# - 03/11/2026 (d08787e): bản đầu – tự đọc dữ liệu, chấm Test, ghi logs/day5_test_metrics.json
# - 03/11/2026 (0ace656): rút gọn, chuyển toàn bộ phần chạy sang src/run_model_comparison.py
# - 16/11/2026: thêm phần đầu file (tác giả, ngày tạo, mục đích, lịch sử sửa); không sửa code

"""Compatibility entry point for the shared, one-time model comparison.

All data filtering, label-time splitting, final Test predictions, and primary
logging now live in ``src.run_model_comparison``. Its log guard prevents an
accidental second evaluation of Test.
"""
from src.run_model_comparison import run_experiment


if __name__ == "__main__":
    run_experiment()
