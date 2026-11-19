# Tác giả: An Nhung (Nhung)
# Ngày tạo: 17/11/2026
# Mục đích: Demo Streamlit cho đề tài dự báo điện năng hộ gia đình (Nhóm 11).
#           N5 (17/11): khung nạp mô hình. N13 (18/11): chọn thời điểm t, dự báo công suất giờ t+1, biểu đồ 24 giờ đến t.
#           N16 (19/11): thêm chế độ "nhập mức tiêu thụ gần đây" (what-if): người dùng nhập công suất 3 giờ gần nhất (t-2, t-1, t),
#           app tính lại 4 đặc trưng (power_lag_1h, power_rolling_mean_3h, power_rolling_std_3h, Global_intensity_at_t),
#           các đặc trưng còn lại giữ như hàng dữ liệu của thời điểm t đã chọn.
#           Chỉ nạp mô hình đã lưu trong models/ và đọc dữ liệu trong data/processed/.
#           Không huấn luyện lại, không chấm Test (không so với nhãn thật, không tính sai số).
# Cách chạy (từ thư mục gốc repo): python -m streamlit run app/app.py
# Dùng lại: src/split.py (load_model_data, feature_columns) - cùng bộ lọc dòng chung với mọi mô hình
# Lịch sử sửa:
# - 17/11/2026: bản khung (N5). Code do Claude viết theo yêu cầu của Nhung; Nhung đọc lại, chạy thử, kiểm tra ca thiếu file.
# - 18/11/2026: bản đầu (N13). Thêm chọn ngày + giờ, dự báo giờ t+1, biểu đồ 24 giờ đến t (đọc hourly_clean.csv).
#               Code do Claude viết theo yêu cầu của Nhung; Nhung chạy thử và đối chiếu một ca với mô hình chạy tay.
# - 19/11/2026: bản hoàn chỉnh (N16). Tách hàm du_bao_gio_toi(); thêm chế độ nhập mức tiêu thụ 3 giờ gần nhất (phương án C);
#               cường độ dòng điện ước tính = công suất x 1000 / điện áp (r = 0,999 giữa hai đại lượng, biên bản họp 17/11);
#               kiểm tra đầu vào, chú thích "dự báo giả định". Code do Claude viết theo yêu cầu của Nhung; Nhung chạy thử,
#               đối chiếu: nhập đúng 3 giá trị thật thì dự báo gần dự báo từ dữ liệu thật.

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
CONG_SUAT_TOI_DA_KW = 7.0    # giới hạn ô nhập; công suất trung bình giờ lớn nhất trong dữ liệu là 6,56 kW (mô hình cây không ngoại suy)
CHE_DO_THAT = "Dùng dữ liệu thật"
CHE_DO_NHAP = "Nhập mức tiêu thụ gần đây (giả định)"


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


def du_bao_gio_toi(mo_hinh, hang):
    """Dự báo công suất giờ t+1 (kW) từ MỘT hàng đặc trưng (DataFrame 1 dòng, đủ 26 cột đúng thứ tự).
    Dùng chung cho chế độ dữ liệu thật và chế độ nhập tay (N16). Chỉ predict, không huấn luyện."""
    return float(mo_hinh.predict(hang)[0])


def tao_hang_gia_dinh(hang, p_t2, p_t1, p_t):
    """Từ hàng đặc trưng thật của thời điểm t, tạo hàng giả định khi người dùng nhập công suất 3 giờ gần nhất (kW).
    Chỉ tính lại 4 đặc trưng phụ thuộc trực tiếp vào 3 số đó; mọi cột khác giữ nguyên.
    Trả về (hàng mới, cường độ ước tính hoặc None nếu thiếu điện áp)."""
    moi = hang.copy()                      # không sửa dữ liệu đã cache
    t_hang = moi.index[0]
    ba_gio = pd.Series([p_t2, p_t1, p_t])
    moi.loc[t_hang, "power_lag_1h"] = p_t                      # power_lag_1h chính là công suất tại giờ t
    moi.loc[t_hang, "power_rolling_mean_3h"] = ba_gio.mean()
    moi.loc[t_hang, "power_rolling_std_3h"] = ba_gio.std()     # ddof=1, giống pandas rolling().std() lúc tạo đặc trưng
    dien_ap = moi.loc[t_hang, "Voltage_at_t"]
    cuong_do = None
    if pd.notna(dien_ap) and dien_ap > 0:
        cuong_do = p_t * 1000 / dien_ap                        # P(kW) = V(V) x I(A) / 1000 (hệ số công suất gần 1)
        moi.loc[t_hang, "Global_intensity_at_t"] = cuong_do
    return moi, cuong_do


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

# ---------- 6. Chọn chế độ ----------
st.subheader("2. Chọn chế độ")
che_do = st.radio("Dự báo từ:", [CHE_DO_THAT, CHE_DO_NHAP], horizontal=True,
                  help="Chế độ giả định: đổi công suất 3 giờ gần nhất để xem dự báo giờ tới thay đổi thế nào.")

t_tiep = t + pd.Timedelta(hours=1)
hang_that = du_lieu.loc[[t], dac_trung]
du_bao_that = du_bao_gio_toi(mo_hinh, hang_that)             # dự báo từ dữ liệu thật của thời điểm t
hien_tai = cong_suat.get(t)  # công suất đo trong giờ t (có thể NaN nếu giờ t thiếu số đo)

hang_dung = hang_that          # hàng đặc trưng đưa vào mô hình (đổi nếu ở chế độ nhập)
du_bao = du_bao_that
cuong_do_uoc_tinh = None
ba_gio = None                  # 3 giá trị người dùng nhập (chỉ có ở chế độ nhập)

if che_do == CHE_DO_NHAP:
    # Giá trị mặc định = công suất thật của 3 giờ đó; giờ nào thiếu số đo thì lấy bằng giá trị giờ t
    p_t_mac_dinh = hien_tai if pd.notna(hien_tai) else hang_that["power_lag_1h"].iloc[0]
    if pd.isna(p_t_mac_dinh):
        p_t_mac_dinh = float(cong_suat.median())
    p_t_mac_dinh = float(min(max(p_t_mac_dinh, 0.0), CONG_SUAT_TOI_DA_KW))

    def mac_dinh(so_gio_truoc):
        gia_tri = cong_suat.get(t - pd.Timedelta(hours=so_gio_truoc))
        gia_tri = p_t_mac_dinh if pd.isna(gia_tri) else float(gia_tri)
        return float(min(max(gia_tri, 0.0), CONG_SUAT_TOI_DA_KW))

    st.caption("Nhập công suất trung bình của 3 giờ gần nhất (kW). Mặc định là số đo thật của thời điểm đã chọn.")
    cot_n2, cot_n1, cot_n0 = st.columns(3)
    khoa = f"{t:%Y%m%d%H}"   # đổi t thì các ô nhập được đặt lại về số đo thật
    cac_o = [
        cot_n2.number_input(f"Công suất giờ {(t - pd.Timedelta(hours=2)):%d/%m %H:%M} (t−2), kW", min_value=0.0,
                            max_value=CONG_SUAT_TOI_DA_KW, value=mac_dinh(2), step=0.1, format="%.2f", key=f"p2_{khoa}"),
        cot_n1.number_input(f"Công suất giờ {(t - pd.Timedelta(hours=1)):%d/%m %H:%M} (t−1), kW", min_value=0.0,
                            max_value=CONG_SUAT_TOI_DA_KW, value=mac_dinh(1), step=0.1, format="%.2f", key=f"p1_{khoa}"),
        cot_n0.number_input(f"Công suất giờ {t:%d/%m %H:%M} (t), kW", min_value=0.0,
                            max_value=CONG_SUAT_TOI_DA_KW, value=mac_dinh(0), step=0.1, format="%.2f", key=f"p0_{khoa}"),
    ]
    if any(v is None for v in cac_o):    # người dùng xóa trống một ô
        st.warning("Hãy nhập đủ 3 giá trị công suất (kW) trước khi xem dự báo.")
        st.stop()
    ba_gio = [float(v) for v in cac_o]
    hang_dung, cuong_do_uoc_tinh = tao_hang_gia_dinh(hang_that, *ba_gio)
    du_bao = du_bao_gio_toi(mo_hinh, hang_dung)
    st.warning(
        "Đây là dự báo giả định: chỉ đổi công suất 3 giờ gần nhất. Điện áp, công tơ phụ, công suất 24 và 168 giờ trước, "
        "lịch… giữ như thời điểm đã chọn. Cường độ dòng điện ước tính = công suất × 1000 / điện áp, nên có thể lệch nhẹ "
        "so với số đo thật."
    )

# ---------- 7. Dự báo giờ t+1 ----------
st.subheader("3. Dự báo giờ tới")


def so_kw(x):
    return f"{x:.2f} kW".replace(".", ",")


if che_do == CHE_DO_NHAP:
    cot_a, cot_b, cot_c = st.columns(3)
    cot_a.metric(f"Dự báo giả định giờ {t_tiep:%d/%m %H:%M} (t+1)", so_kw(du_bao),
                 delta=f"{du_bao - du_bao_that:+.2f} kW so với dự báo từ dữ liệu thật".replace(".", ","))
    cot_b.metric("Dự báo từ dữ liệu thật", so_kw(du_bao_that))
    if cuong_do_uoc_tinh is not None:
        cuong_do_that = hang_that["Global_intensity_at_t"].iloc[0]
        cot_c.metric("Cường độ ước tính (A)", f"{cuong_do_uoc_tinh:.2f}".replace(".", ","))
        cot_c.caption(f"Số đo thật ở thời điểm đã chọn: {cuong_do_that:.2f} A".replace(".", ","))
    else:
        cot_c.metric("Cường độ ước tính (A)", "thiếu điện áp")
else:
    cot_a, cot_b = st.columns(2)
    cot_a.metric(f"Dự báo công suất giờ {t_tiep:%d/%m %H:%M} (t+1)", so_kw(du_bao))
    if pd.notna(hien_tai):
        cot_b.metric(f"Công suất đo giờ {t:%d/%m %H:%M} (t)", so_kw(hien_tai),
                     delta=f"{du_bao - hien_tai:+.2f} kW so với giờ t".replace(".", ","))
    else:
        cot_b.metric(f"Công suất đo giờ {t:%d/%m %H:%M} (t)", "thiếu số đo")

if t_tiep >= MOC_TEST:
    st.info("Thời điểm này thuộc giai đoạn Test của nhóm (đã chấm Test một lần). Demo chỉ hiện dự báo, "
            "không hiện giá trị thật của giờ t+1 và không tính sai số.")

# ---------- 8. Biểu đồ 24 giờ đến t ----------
st.subheader(f"4. Công suất {SO_GIO_LICH_SU} giờ gần nhất (đến giờ t) và điểm dự báo t+1")
lich_su = cong_suat.reindex(pd.date_range(end=t, periods=SO_GIO_LICH_SU, freq="h"))
if ba_gio is not None:
    lich_su.iloc[-3:] = ba_gio       # chế độ nhập: 3 điểm cuối là số người dùng nhập
diem_cuoi = ba_gio[-1] if ba_gio is not None else hien_tai
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(lich_su.index, lich_su.values, marker="o", markersize=3, color="#444444", label="Công suất (kW)")
if ba_gio is not None:
    ax.scatter(lich_su.index[-3:], ba_gio, color="#ff7f0e", zorder=3, s=36, label="Giá trị bạn nhập")
ax.scatter([t_tiep], [du_bao], color="#d62728", zorder=3, label="Dự báo t+1 (kW)")
if pd.notna(diem_cuoi):
    ax.plot([t, t_tiep], [diem_cuoi, du_bao], linestyle="--", color="#d62728", linewidth=1)
ax.set_xlabel("Thời điểm")
ax.set_ylabel("Global_active_power (kW)")
ax.grid(alpha=0.2)
ax.legend(loc="best", frameon=False)   # để matplotlib tự chọn góc ít đè lên đường nhất
fig.autofmt_xdate()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
so_thieu = int(cong_suat.reindex(pd.date_range(end=t, periods=SO_GIO_LICH_SU, freq="h")).isna().sum())
if so_thieu:
    st.caption(f"Có {so_thieu} giờ trong {SO_GIO_LICH_SU} giờ này thiếu số đo nên đường bị ngắt.")

with st.expander("Danh sách đặc trưng đưa vào mô hình"):
    st.dataframe(hang_dung.T.rename(columns={t: f"t = {t:%d/%m/%Y %H:%M}"}))
