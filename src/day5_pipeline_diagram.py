"""Sơ đồ pipeline thực tế của phần Nhung ngày 5."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
boxes=[
("1. Dữ liệu đầu vào", "data/processed/hourly_clean.csv\n7 phép đo theo giờ, cột *_ffill và cờ thiếu\n\nĐầu ra: lưới giờ liên tục và trạng thái thiếu", "#FFFFFF"),
("2. Tạo đặc trưng", "src/features.py\nnotebooks/03_features.ipynb\n\nĐo lường đến giờ t; lịch cho t+1\nX(t), y = Global_active_power(t+1)\nĐầu ra: data/processed/features.csv", "#F2F2F2"),
("3. Chia theo thời gian", "src/modeling.py: prepare_train\nsrc/split.py\n\nChia theo thời điểm của nhãn\nTrain: 12/2006–11/2009\nTest: 12/2009–11/2010\nĐầu ra: X_train/y_train, X_test/y_test", "#FFFFFF"),
("4. Huấn luyện/chốt trên Train", "notebooks/04_baseline.ipynb\nnotebooks/05_models.ipynb\nsrc/modeling.py\n\nNaive t−1/t−24; LR median + scaler\nRF mặc định; XGB chọn theo RMSE CV-Train\nĐầu ra: RF/XGB đã fit (.joblib)", "#F2F2F2"),
("5. Đánh giá Test một lần", "src/day5_test_evaluation.py\nsrc/evaluate.py\n\nNaive, LR, RF đã lưu, XGB đã lưu\nRMSE, MAE, R² trên nhãn Test quan sát được\nĐầu ra: logs/experiment_log_nhung_day5_test.xlsx", "#FFFFFF"),
("6. Diễn giải", "src/day5_interpretation.py\n\nImportance RF/XGB; hệ số LR chuẩn hóa\nĐối chiếu EDA: data/eda_rq2_tuong_quan_tre.csv\nĐầu ra: figures/05_*.png và .svg", "#F2F2F2"),
]
fig,ax=plt.subplots(figsize=(20,8)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
x0,gap,w,y,h=0.012,0.014,0.151,0.33,0.50
for i,(title,body,color) in enumerate(boxes):
 x=x0+i*(w+gap); p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01',linewidth=1.2,edgecolor='#111111',facecolor=color); ax.add_patch(p)
 ax.text(x+w/2,y+h-0.055,title,ha='center',va='top',fontsize=10,fontweight='bold',wrap=True)
 ax.text(x+w/2,y+h-0.13,body,ha='center',va='top',fontsize=8.4,linespacing=1.35,wrap=True)
for i in range(len(boxes)-1):
 x=x0+i*(w+gap); ax.add_patch(FancyArrowPatch((x+w,y+h/2),(x+w+gap,y+h/2),arrowstyle='-|>',mutation_scale=13,linewidth=1.4,color='#000000',zorder=8))
ax.text(0.5,0.19,'Chống rò rỉ: chia theo thời điểm của nhãn; imputer/scaler/chọn mô hình chỉ fit trên Train; Test không dùng để tinh chỉnh.',ha='center',va='center',fontsize=10,fontweight='bold',wrap=True)
ax.text(0.5,0.10,'XGBoost Test đã có kết quả EXP-004; phần chạy bổ sung không dự đoán XGBoost lại.',ha='center',va='center',fontsize=10,wrap=True)
fig.tight_layout(); fig.savefig(OUT/'05_pipeline_overview.png',dpi=200,bbox_inches='tight'); fig.savefig(OUT/'05_pipeline_overview.svg',bbox_inches='tight'); plt.close(fig)
print('Saved PNG/SVG pipeline diagram.')

