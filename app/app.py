# Tác giả: An Nhung (Nhung)
# Ngày tạo: 17/11/2026
# Mục đích: Demo Streamlit cho đề tài dự báo điện năng hộ gia đình (Nhóm 11).
#           N5 (17/11): khung nạp mô hình. N13 (18/11): chọn thời điểm t, dự báo công suất giờ t+1, biểu đồ 24 giờ đến t.
#           Chỉ nạp mô hình đã lưu trong models/ và đọc dữ liệu trong data/processed/.
#           Không huấn luyện lại, không chấm Test (không so với nhãn thật, không tính sai số).
# Cách chạy (từ thư mục gốc repo): python -m streamlit run app/app.py
# Dùng lại: src/split.py (load_model_data, feature_columns) - cùng bộ lọc dòng chung với mọi mô hình
# Lịch sử sửa:
# - 17/11/2026: bản khung (N5). Code do Claude viết theo yêu cầu của Nhung; Nhung đọc lại, chạy thử, kiểm tra ca thiếu file.
# - 18/11/2026: bản đầu (N13). Thêm chọn ngày + giờ, dự báo giờ t+1, biểu đồ 24 giờ đến t (đọc hourly_clean.csv).
#               Code do Claude viết theo yêu cầu của Nhung; Nhung chạy thử và đối chiếu một ca với mô hình chạy tay.

import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# ---------- 1. Tìm thư mục gốc repo (thư mục có data/), đi lên mọi cấp ----------
THU_MUC_APP = Path(__file__).resolve().parent
ROOT = next(p for p in [THU_MUC_APP, *THU_MUC_APP.parents] if (p / "data").exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.split import feature_columns, load_model_data  # noqa: E402  (import sau khi thêm ROOT vào sys.path)

# ---------- 2. Hằng số: đổi mô hình chỉ cần sửa TEN_FILE_MO_HINH ----------
TEN_FILE_MO_HINH = "xgboost_best_train_cv.joblib"   # mô hình cuối (XGBoost tối ưu, chốt ở N6 theo RMSE CV-Train)
DUONG_DAN_MO_HINH = ROOT / "models" / TEN_FILE_MO_HINH
DUONG_DAN_DAC_TRUNG = ROOT / "data" / "processed" / "features.csv"
DUONG_DAN_THEO_GIO = ROOT / "data" / "processed" / "hourly_clean.csv"
MOC_TEST = pd.Timestamp("2009-12-01 00:00")          # nhãn t+1 từ mốc này là Test (quy ước nhóm, src/split.py)
SO_GIO_LICH_SU = 24


# ---------- 3. Hàm nạp có cache (chỉ nạp 1 lần, không nạp lại mỗi lần bấm) ----------
@st.cache_resource
def nap_mo_hinh(duong_dan):
    """Nạp pipeline đã lưu (imputer + mô hình). Không huấn luyện lại."""
    return joblib.load(duong_dan)


@st.cache_data
def nap_du_lieu(duong_dan):
    """Đọc features.csv và áp dụng bộ lọc dòng chung (src/split.py)."""
    return load_model_data(duong_dan)


@st.cache_data
def nap_cong_suat_theo_gio(duong_dan):
    """Công suất thực từng giờ (kW), chỉ để vẽ lịch sử. Giờ thiếu dữ liệu là NaN."""
    bang = pd.read_csv(duong_dan, usecols=["datetime", "Global_active_power"], parse_dates=["datetime"])
    return bang.set_index("datetime")["Global_active_power"]


# ---------- 4. Giao diện ----------
st.set_page_config(page_title="Dự báo điện năng hộ gia đình - Nhóm 11", layout="wide")
st.title("Dự báo công suất tiêu thụ điện giờ tới – Nhóm 11")
st.info("Demo chỉ nạp mô hình đã lưu, không huấn luyện lại, không chấm Test.")

# Kiểm tra thiếu file trước khi nạp: báo lỗi gọn thay vì văng traceback
for ten, duong_dan in [("file mô hình", DUONG_DAN_MO_HINH), ("bảng đặc trưng", DUONG_DAN_DAC_TRUNG),
                       ("bảng công suất theo giờ", DUONG_DAN_THEO_GIO)]:
    if not duong_dan.exists():
        st.error(f"Không tìm thấy {ten}: {duong_dan}")
        st.stop()

mo_hinh = nap_mo_hinh(DUONG_DAN_MO_HINH)
du_lieu = nap_du_lieu(DUONG_DAN_DAC_TRUNG)
cong_suat = nap_cong_suat_theo_gio(DUONG_DAN_THEO_GIO)
dac_trung = feature_columns(du_lieu)

dau, cuoi = du_lieu.index.min(), du_lieu.index.max()
st.caption(
    f"Mô hình: {type(mo_hinh.named_steps['model']).__name__} ({TEN_FILE_MO_HINH}, {len(dac_trung)} đặc trưng) · "
    f"Thời điểm t chọn được từ {dau:%d/%m/%Y %H:%M} đến {cuoi:%d/%m/%Y %H:%M}"
)

# ---------- 5. Chọn thời điểm t ----------
st.subheader("1. Chọn thời điểm t")
cot_ngay, cot_gio = st.columns(2)
ngay = cot_ngay.date_input("Ngày", value=date(2009, 11, 15), min_value=dau.date(), max_value=cuoi.date(),
                           format="DD/MM/YYYY")
gio = cot_gio.selectbox("Giờ (giờ bắt đầu của khung 1 giờ)", list(range(24)), index=18,
                        format_func=lambda h: f"{h:02d}:00")
t = pd.Timestamp(ngay) + pd.Timedelta(hours=gio)

if t not in du_lieu.index:
    st.warning(
        f"Không có dữ liệu để dự báo tại {t:%d/%m/%Y %H:%M}: giờ này nằm ngoài khoảng dữ liệu "
        "hoặc bị loại (thiếu dữ liệu, 168 giờ đầu chuỗi). Hãy chọn thời điểm khác."
    )
    st.stop()

# ---------- 6. Dự báo giờ t+1 ----------
t_tiep = t + pd.Timedelta(hours=1)
du_bao = float(mo_hinh.predict(du_lieu.loc[[t], dac_trung])[0])
hien_tai = cong_suat.get(t)  # công suất đo trong giờ t (có thể NaN nếu giờ t thiếu số đo)

st.subheader("2. Dự báo giờ tới")
cot_a, cot_b = st.columns(2)
cot_a.metric(f"Dự báo công suất giờ {t_tiep:%d/%m %H:%M} (t+1)", f"{du_bao:.2f} kW".replace(".", ","))
if pd.notna(hien_tai):
    cot_b.metric(f"Công suất đo giờ {t:%d/%m %H:%M} (t)", f"{hien_tai:.2f} kW".replace(".", ","),
                 delta=f"{du_bao - hien_tai:+.2f} kW so với giờ t".replace(".", ","))
else:
    cot_b.metric(f"Công suất đo giờ {t:%d/%m %H:%M} (t)", "thiếu số đo")

if t_tiep >= MOC_TEST:
    st.info("Thời điểm này thuộc giai đoạn Test của nhóm (đã chấm Test một lần). Demo chỉ hiện dự báo, "
            "không hiện giá trị thật của giờ t+1 và không tính sai số.")

# ---------- 7. Biểu đồ 24 giờ đến t ----------
st.subheader(f"3. Công suất {SO_GIO_LICH_SU} giờ gần nhất (đến giờ t) và điểm dự báo t+1")
lich_su = cong_suat.reindex(pd.date_range(end=t, periods=SO_GIO_LICH_SU, freq="h"))
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(lich_su.index, lich_su.values, marker="o", markersize=3, color="#444444", label="Công suất đo (kW)")
ax.scatter([t_tiep], [du_bao], color="#d62728", zorder=3, label="Dự báo t+1 (kW)")
if pd.notna(hien_tai):
    ax.plot([t, t_tiep], [hien_tai, du_bao], linestyle="--", color="#d62728", linewidth=1)
ax.set_xlabel("Thời điểm")
ax.set_ylabel("Global_active_power (kW)")
ax.grid(alpha=0.2)
ax.legend(loc="upper left", frameon=False)
fig.autofmt_xdate()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
so_thieu = int(lich_su.isna().sum())
if so_thieu:
    st.caption(f"Có {so_thieu} giờ trong {SO_GIO_LICH_SU} giờ này thiếu số đo nên đường bị ngắt.")

with st.expander("Danh sách đặc trưng và giá trị tại t"):
    st.dataframe(du_lieu.loc[[t], dac_trung].T.rename(columns={t: f"t = {t:%d/%m/%Y %H:%M}"}))
