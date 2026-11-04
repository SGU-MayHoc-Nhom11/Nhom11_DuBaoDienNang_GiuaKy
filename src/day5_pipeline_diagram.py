"""Vẽ sơ đồ quy trình dự báo công suất điện của Nhóm 11."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIGURE_SIZE = (11.4, 7.35)
CARD_WIDTH, CARD_HEIGHT = 3.24, 2.02
MARGIN, GAP = 0.42, 0.42

STEPS = (
    (
        "Dữ liệu theo giờ",
        "7 phép đo trên lưới giờ liên tục\n"
        "Giữ cờ thiếu và các cột *_ffill",
        "data/processed/hourly_clean.csv",
    ),
    (
        "Tạo đặc trưng và nhãn",
        "Dùng quan sát đến hết giờ t\n"
        "Tạo biến lịch và nhãn cho giờ t+1",
        "src/features.py\n"
        "notebooks/03_features.ipynb\n"
        "data/processed/features.csv",
    ),
    (
        "Lọc và chia tập",
        "Bỏ 168 dòng đầu và nhãn thiếu\n"
        "Bỏ dòng thiếu Naive t−1/t−24\n"
        "Chia theo thời điểm của nhãn t+1",
        "src/split.py\n"
        "load_model_data() · time_split()",
    ),
    (
        "Huấn luyện trên Train",
        "Huấn luyện LR, RF và XGBoost\n"
        "Chốt XGBoost theo RMSE CV-Train\n"
        "Lưu RF và XGBoost (.joblib)",
        "src/modeling.py\n"
        "src/run_model_comparison.py",
    ),
    (
        "Đánh giá Test một lần",
        "Naive, LR, RF và XGBoost tối ưu\n"
        "Đánh giá trên cùng 8.272 dòng Test\n"
        "Báo cáo RMSE, MAE và R²",
        "src/run_model_comparison.py\n"
        "src/evaluate.py\n"
        "logs/experiment_log_nhung_day5_test.xlsx",
    ),
    (
        "Diễn giải kết quả",
        "Tầm quan trọng đặc trưng RF/XGB\n"
        "Hệ số LR trên đặc trưng chuẩn hóa\n"
        "Đối chiếu với kết quả EDA",
        "src/day5_interpretation.py\n"
        "data/eda_rq2_tuong_quan_tre.csv\n"
        "figures/05_*.png và .svg",
    ),
)


def draw_step(
    ax: Axes,
    number: int,
    position: tuple[float, float],
    title: str,
    summary: str,
    paths: str,
) -> None:
    x, y = position
    top = y + CARD_HEIGHT
    left = x + 0.19
    ax.add_patch(FancyBboxPatch(
        position, CARD_WIDTH, CARD_HEIGHT,
        boxstyle="round,pad=0,rounding_size=0.09",
        facecolor="white", edgecolor="black", linewidth=1.05,
    ))
    badge = (left + 0.14, top - 0.28)
    ax.add_patch(Circle(badge, 0.14, facecolor="white", edgecolor="black", linewidth=1.0))
    ax.text(*badge, f"{number:02d}", ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(left + 0.39, badge[1], title, va="center", fontsize=13.0, weight="bold")
    ax.text(left, top - 0.55, summary, va="top", fontsize=11.6, linespacing=1.3)

    ax.hlines(y + 0.70, left, x + CARD_WIDTH - 0.19, color="black", linewidth=0.65)
    ax.text(left, y + 0.56, paths, va="top", fontsize=9.6, linespacing=1.22)


def connect(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=13,
        linewidth=1.15, color="black", shrinkA=3, shrinkB=3,
    ))


def main() -> None:
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    width, height = FIGURE_SIZE
    right_margin = width - MARGIN

    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": "black"}):
        fig = plt.figure(figsize=FIGURE_SIZE, facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height))
        ax.set_axis_off()

        ax.text(MARGIN, 7.04, "Quy trình dự báo công suất điện giờ kế tiếp",
                va="top", fontsize=23, weight="bold")
        ax.text(MARGIN, 6.57, "Nhóm 11  /  Global_active_power tại giờ t+1",
                va="center", fontsize=11.8)
        ax.text(right_margin, 6.57, "25.545 dòng Train  ·  8.272 dòng Test",
                ha="right", va="center", fontsize=11.6, weight="bold")
        ax.hlines(6.34, MARGIN, right_margin, color="black", linewidth=1.05)

        top_y, bottom_y = 3.91, 1.27
        columns = [MARGIN + index * (CARD_WIDTH + GAP) for index in range(3)]
        positions = [(x, top_y) for x in columns] + [(x, bottom_y) for x in reversed(columns)]
        ax.text(MARGIN, 6.14, "CHUẨN BỊ DỮ LIỆU", va="center", fontsize=10.6, weight="bold")
        ax.text(MARGIN, 3.50, "HUẤN LUYỆN, ĐÁNH GIÁ VÀ DIỄN GIẢI",
                va="center", fontsize=10.6, weight="bold")

        for number, (position, step) in enumerate(zip(positions, STEPS), start=1):
            draw_step(ax, number, position, *step)

        top_mid = top_y + CARD_HEIGHT / 2
        bottom_mid = bottom_y + CARD_HEIGHT / 2
        for left, right in zip(columns, columns[1:]):
            connect(ax, (left + CARD_WIDTH, top_mid), (right, top_mid))
            connect(ax, (right, bottom_mid), (left + CARD_WIDTH, bottom_mid))

        turn_x = columns[-1] + CARD_WIDTH / 2
        connect(ax, (turn_x, top_y), (turn_x, bottom_y + CARD_HEIGHT))

        ax.hlines(0.98, MARGIN, right_margin, color="black", linewidth=1.05)
        ax.text(MARGIN, 0.77, "KIỂM SOÁT RÒ RỈ DỮ LIỆU",
                va="center", fontsize=10.6, weight="bold")
        ax.text(
            MARGIN, 0.57,
            "Chia theo giờ của nhãn t+1. Chỉ dùng Train để học tham số tiền xử lý và chọn cấu hình.\n"
            "Tập Test chỉ dùng để đánh giá cấu hình đã chốt.",
            va="top", fontsize=11.0, linespacing=1.32,
        )

        fig.savefig(output / "05_pipeline_overview.png", dpi=300)
        fig.savefig(output / "05_pipeline_overview.svg", metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
