# Tác giả: An Nhung (Nhung)
# Ngày tạo: 17/11/2026
# Mục đích: N5 - khung demo Streamlit cho đề tài dự báo điện năng hộ gia đình (Nhóm 11).
#           Chỉ nạp mô hình đã lưu trong models/ và bảng đặc trưng data/processed/features.csv.
#           Không huấn luyện lại, không chấm Test.
# Cách chạy (từ thư mục gốc repo): python -m streamlit run app/app.py
# Dùng lại: src/split.py (load_model_data, feature_columns) - cùng bộ lọc dòng chung với mọi mô hình
# Lịch sử sửa:
# - 17/11/2026: bản khung (N5). Code do Claude viết theo yêu cầu của Nhung; Nhung đọc lại, chạy thử, kiểm tra ca thiếu file.

import sys
from pathlib import Path

import joblib
import streamlit as st

# ---------- 1. Tìm thư mục gốc repo (thư mục có data/), đi lên mọi cấp ----------
THU_MUC_APP = Path(__file__).resolve().parent
ROOT = next(p for p in [THU_MUC_APP, *THU_MUC_APP.parents] if (p / "data").exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.split import feature_columns, load_model_data  # noqa: E402  (import sau khi thêm ROOT vào sys.path)

# ---------- 2. Hằng số: đổi mô hình chỉ cần sửa TEN_FILE_MO_HINH ----------
TEN_FILE_MO_HINH = "xgboost_best_train_cv.joblib"   # mô hình cuối hiện tại (XGBoost tối ưu, EXP-013/017)
DUONG_DAN_MO_HINH = ROOT / "models" / TEN_FILE_MO_HINH
DUONG_DAN_DAC_TRUNG = ROOT / "data" / "processed" / "features.csv"


# ---------- 3. Hàm nạp có cache (chỉ nạp 1 lần, không nạp lại mỗi lần bấm) ----------
@st.cache_resource
def nap_mo_hinh(duong_dan):
    """Nạp pipeline đã lưu (imputer + mô hình). Không huấn luyện lại."""
    return joblib.load(duong_dan)


@st.cache_data
def nap_du_lieu(duong_dan):
    """Đọc features.csv và áp dụng bộ lọc dòng chung (src/split.py)."""
    return load_model_data(duong_dan)


# ---------- 4. Giao diện ----------
st.set_page_config(page_title="Dự báo điện năng hộ gia đình - Nhóm 11", layout="wide")
st.title("Dự báo công suất tiêu thụ điện giờ tới – Nhóm 11")
st.info("Demo chỉ nạp mô hình đã lưu, không huấn luyện lại, không chấm Test.")

# Kiểm tra thiếu file trước khi nạp: báo lỗi gọn thay vì văng traceback
for ten, duong_dan in [("file mô hình", DUONG_DAN_MO_HINH), ("bảng đặc trưng", DUONG_DAN_DAC_TRUNG)]:
    if not duong_dan.exists():
        st.error(f"Không tìm thấy {ten}: {duong_dan}")
        st.stop()

mo_hinh = nap_mo_hinh(DUONG_DAN_MO_HINH)
du_lieu = nap_du_lieu(DUONG_DAN_DAC_TRUNG)
dac_trung = feature_columns(du_lieu)

cot1, cot2, cot3 = st.columns(3)
cot1.metric("File mô hình", TEN_FILE_MO_HINH)
cot2.metric("Số đặc trưng mô hình dùng", len(dac_trung))
cot3.metric("Số giờ có dữ liệu", f"{len(du_lieu):,}".replace(",", "."))

st.caption(
    f"Kiểu mô hình: {type(mo_hinh.named_steps['model']).__name__} "
    f"(pipeline: {' → '.join(mo_hinh.named_steps)}) · "
    f"Thời điểm dự báo t từ {du_lieu.index.min():%d/%m/%Y %H:%M} đến {du_lieu.index.max():%d/%m/%Y %H:%M}"
)

with st.expander("Danh sách đặc trưng"):
    st.write(dac_trung)

st.write("Phần chọn thời điểm và dự báo giờ tới: làm ở bản 18/11 (N13).")