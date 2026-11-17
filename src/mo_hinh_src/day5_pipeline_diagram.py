# Tác giả: An Nhung (Nhung)
# Ngày tạo: 03/11/2026 (commit d08787e)
# Mục đích: Vẽ sơ đồ pipeline 6 bước bằng matplotlib, xuất figures/mo_hinh_figures/05_pipeline_overview.png và .svg.
#           Từ 15/11/2026 báo cáo dùng hình vẽ tay figures/mo_hinh_figures/05_pipeline_ve_tay_Nhung.drawio
#           (Hình 5.1); file này giữ lại làm bản cũ, không xoá.
# Lịch sử sửa:
# - 03/11/2026 (d08787e): bản đầu
# - 03/11/2026 (0ace656): sửa bước 3, 5 theo bộ lọc dòng chung và run_model_comparison.py
# - 04/11/2026 (942f4da): sửa chữ ô đánh giá Test
# - 04/11/2026 (921af3d): viết lại thành các hàm draw_step(), connect(), main()
# - 04/11/2026 (33bab71): đổi bố cục, thêm bảng màu và biểu tượng cho từng bước
# - 04/11/2026 (170efa7): chỉnh kích thước hình, ô và tiêu đề
# - 04/11/2026 (0c5e455): sửa nội dung bước 1, 2 (kiểm tra chất lượng, EDA chọn lag)
# - 16/11/2026: thêm phần đầu file (tác giả, ngày tạo, mục đích, lịch sử sửa); không sửa code

"""Vẽ sơ đồ quy trình dự báo công suất điện của Nhóm 11."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[2]
FIGURE_SIZE = (12.8, 9.62)
MARGIN, GAP = 0.42, 0.49
CARD_WIDTH = (FIGURE_SIZE[0] - 2 * MARGIN - 2 * GAP) / 3
CARD_HEIGHT = 2.57
NAVY = "#10274B"

# Mỗi bước có màu cho nét vẽ, dải tiêu đề và khung tên tệp.
PALETTE = (
    ("#00718D", "#36DAF4", "#E3F9FD"),  # dữ liệu
    ("#6433B5", "#C4A0FF", "#F2EAFF"),  # đặc trưng
    ("#984900", "#FFBE36", "#FFF3D7"),  # chia tập
    ("#1D6B40", "#86EC8A", "#EAF9E9"),  # huấn luyện
    ("#9D2456", "#FF80AB", "#FFEAF3"),  # đánh giá
    ("#284EB3", "#86AAFF", "#EAF0FF"),  # diễn giải
)

STEPS = (
    (
        "Làm sạch dữ liệu gốc",
        "Kiểm tra chất lượng, xử lý thiếu,\n"
        "đánh dấu ngoại lệ.\n"
        "Tổng hợp theo giờ, tạo cờ thiếu và *_ffill.",
        "ZIP trong data/raw/ → giải nén TXT\n"
        "household_power_consumption.txt",
        "notebooks/01_cleaning.ipynb",
        "data/processed/hourly_clean.csv\n"
        "34.588 giờ → EDA: notebooks/02_eda.ipynb",
    ),
    (
        "Tạo đặc trưng và nhãn",
        "Dùng quan sát đến hết giờ t.\n"
        "Tạo biến lịch và nhãn cho giờ t+1.\n"
        "EDA hỗ trợ chọn lag 1, 24 và 168 giờ.",
        "data/processed/hourly_clean.csv",
        "src/features.py\n"
        "notebooks/03_features.ipynb",
        "data/processed/features.csv",
    ),
    (
        "Lọc và chia tập",
        "Bỏ 168 dòng đầu, dòng thiếu nhãn\n"
        "và dòng thiếu Naive t−1/t−24.\n"
        "Chia theo giờ nhãn t+1.",
        "data/processed/features.csv",
        "src/split.py\n"
        "load_model_data() · time_split()",
        "25.545 dòng Train · 8.272 dòng Test",
    ),
    (
        "Huấn luyện trên Train",
        "TimeSeriesSplit 5 fold trên Train.\n"
        "Fit trên Train fold: SimpleImputer(median)\n"
        "và StandardScaler (chỉ cho LR).\n"
        "GridSearchCV chọn XGBoost theo RMSE.",
        "25.545 dòng Train",
        "src/modeling.py\n"
        "src/run_model_comparison.py",
        "LR, RF, XGBoost đã fit\n"
        "Lưu RF và XGBoost (.joblib)",
    ),
    (
        "Đánh giá Test một lần",
        "Naive, LR, RF và XGBoost tối ưu.\n"
        "Tính RMSE, MAE và R² trên cùng Test.",
        "8.272 dòng Test + mô hình đã chốt",
        "src/run_model_comparison.py\n"
        "src/evaluate.py",
        "logs/day5_test_metrics.json\n"
        "logs/experiment_log.xlsx (sau khi gộp)",
    ),
    (
        "Diễn giải kết quả",
        "Trích tầm quan trọng đặc trưng RF/XGB\n"
        "và hệ số LR sau chuẩn hóa.",
        "RF/XGB (.joblib) + dữ liệu Train\n"
        "Kết quả EDA để đối chiếu",
        "src/day5_interpretation.py",
        "Bảng CSV trong data/processed/\n"
        "Biểu đồ figures/05_*.png và .svg",
    ),
)


def rounded_box(ax: Axes, x: float, y: float, width: float, height: float,
                fill: str, border: str = "none", radius: float = 0.12,
                linewidth: float = 0.0, zorder: int = 1) -> FancyBboxPatch:
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill, edgecolor=border, linewidth=linewidth, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_icon(ax: Axes, number: int, cx: float, cy: float, color: str) -> None:
    """Vẽ biểu tượng vector đơn giản, độc lập với font emoji."""
    ax.add_patch(Circle((cx, cy), 0.195, facecolor="white", edgecolor=color,
                        linewidth=1.25, zorder=6))
    if number == 1:  # tia điện
        points = [(-.025, .145), (.055, .145), (.005, .025), (.092, .025),
                  (-.035, -.145), (-.005, -.025), (-.095, -.025)]
        ax.add_patch(Polygon([(cx + x, cy + y) for x, y in points],
                             closed=True, facecolor=color, edgecolor=color, zorder=7))
    elif number == 2:  # đồng hồ t -> t+1
        ax.add_patch(Circle((cx, cy), .105, fill=False, edgecolor=color,
                            linewidth=1.8, zorder=7))
        ax.plot([cx, cx], [cy, cy + .068], color=color, linewidth=1.8, zorder=7)
        ax.plot([cx, cx + .060], [cy, cy - .040], color=color, linewidth=1.8, zorder=7)
    elif number == 3:  # phễu lọc
        ax.add_patch(Polygon([(cx-.11, cy+.09), (cx+.11, cy+.09),
                              (cx+.035, cy-.005), (cx+.035, cy-.105),
                              (cx-.035, cy-.105), (cx-.035, cy-.005)],
                             closed=True, fill=False, edgecolor=color,
                             linewidth=1.8, zorder=7))
    elif number == 4:  # cây mô hình
        ax.plot([cx, cx-.085], [cy+.075, cy-.07], color=color, linewidth=1.8, zorder=7)
        ax.plot([cx, cx+.085], [cy+.075, cy-.07], color=color, linewidth=1.8, zorder=7)
        for px, py in ((cx,cy+.085), (cx-.085,cy-.075), (cx+.085,cy-.075)):
            ax.add_patch(Circle((px,py), .027, facecolor=color, zorder=8))
    elif number == 5:  # biểu đồ sai số
        for dx, bar_height in ((-.09,.065), (0,.12), (.09,.09)):
            ax.plot([cx+dx,cx+dx], [cy-.08,cy-.08+bar_height],
                    color=color, linewidth=3.3, solid_capstyle="round", zorder=7)
        ax.plot([cx-.125,cx+.125], [cy-.105,cy-.105],
                color=color, linewidth=1.4, zorder=7)
    else:  # kính lúp phân tích
        ax.add_patch(Circle((cx-.025,cy+.025), .085, fill=False,
                            edgecolor=color, linewidth=1.9, zorder=7))
        ax.plot([cx+.04,cx+.11], [cy-.04,cy-.11], color=color,
                linewidth=2.2, solid_capstyle="round", zorder=7)


def draw_step(ax: Axes, number: int, position: tuple[float, float],
              title: str, summary: str, inputs: str, code: str, outputs: str) -> None:
    x, y = position
    accent, header, tint = PALETTE[number - 1]
    top = y + CARD_HEIGHT
    text_x = x + .23

    rounded_box(ax, x + .038, y - .052, CARD_WIDTH, CARD_HEIGHT,
                "#CBD9EB", radius=.16, zorder=2)
    card = rounded_box(ax, x, y, CARD_WIDTH, CARD_HEIGHT,
                       "white", radius=.16, zorder=3)
    band = Rectangle((x, top - .56), CARD_WIDTH, .56, facecolor=header, zorder=4)
    band.set_clip_path(card)
    ax.add_patch(band)
    rounded_box(ax, x, y, CARD_WIDTH, CARD_HEIGHT,
                "none", border=accent, radius=.16, linewidth=1.2, zorder=5)
    rounded_box(ax, x + .12, y + .11, CARD_WIDTH - .24, 1.04,
                tint, radius=.08, zorder=4)

    badge = (x + .31, top - .28)
    ax.add_patch(Circle(badge, .17, facecolor="white", edgecolor=accent,
                        linewidth=1.5, zorder=6))
    ax.text(*badge, f"{number:02d}", ha="center", va="center",
            fontsize=10.0, weight="bold", color="black", zorder=7)
    ax.text(x + .57, badge[1], title, va="center", fontsize=12.0,
            weight="bold", color="black", zorder=7)
    draw_icon(ax, number, x + CARD_WIDTH - .30, badge[1], accent)

    ax.plot([x + .135] * 2, [top - .74, y + 1.29], color=accent,
            linewidth=2.3, solid_capstyle="round", zorder=5)
    ax.text(text_x, top - .69, summary, va="top", fontsize=10.7,
            linespacing=1.16, color="black", zorder=5)

    row_y = y + 1.05
    line_height = .167
    for label, value in (("Vào:", inputs), ("Mã:", code), ("Ra:", outputs)):
        ax.text(text_x, row_y, label, va="top", fontsize=9.2, weight="bold", zorder=5)
        lines = value.splitlines()
        for line in lines:
            ax.text(x + .65, row_y, line, va="top", fontsize=9.1, zorder=5)
            row_y -= line_height
        row_y -= .032


def connect(ax: Axes, start: tuple[float, float],
            end: tuple[float, float], color: str) -> None:
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=18,
        linewidth=2.5, color=color, shrinkA=6, shrinkB=6, zorder=6,
    ))


def draw_header(ax: Axes, width: float, y: float) -> None:
    top = y + 1.06
    banner = rounded_box(ax, .24, y, width - .48, 1.06, "#ADF2FC",
                         radius=.20)
    for points, color in (
        ([(8.95, y), (9.94, top), (12.56, top), (12.56, y)], "#48D7F1"),
        ([(9.30, y), (10.29, top), (12.56, top), (12.56, y)], NAVY),
    ):
        stripe = Polygon(points, facecolor=color, edgecolor="none", zorder=2)
        stripe.set_clip_path(banner)
        ax.add_patch(stripe)

    # Ngôi nhà, tia điện và đường mạch gợi bài toán dự báo điện hộ gia đình.
    ax.plot([10.44, 10.66, 10.84, 11.05], [y + .26, y + .26, y + .44, y + .44],
            color="#46DFFC", linewidth=1.7, zorder=3)
    ax.plot([11.70, 11.91, 12.05, 12.26], [y + .48, y + .48, y + .62, y + .62],
            color="#46DFFC", linewidth=1.7, zorder=3)
    for center in ((10.44, y + .26), (12.26, y + .62)):
        ax.add_patch(Circle(center, .043, facecolor=NAVY, edgecolor="#46DFFC",
                            linewidth=1.7, zorder=4))
    ax.add_patch(Polygon(
        [(11.05, y + .22), (11.05, y + .57), (10.93, y + .57), (11.38, y + .90),
         (11.82, y + .57), (11.70, y + .57), (11.70, y + .22)],
        facecolor="#173D68", edgecolor="#46DFFC", linewidth=2.2,
        joinstyle="round", zorder=4,
    ))
    ax.add_patch(Polygon(
        [(11.35, y + .67), (11.46, y + .67), (11.39, y + .55), (11.50, y + .55),
         (11.31, y + .32), (11.35, y + .48), (11.26, y + .48)],
        facecolor="#FFDC47", edgecolor="none", zorder=5,
    ))

    ax.text(.57, y + .70, "Quy trình dự báo công suất điện giờ kế tiếp",
            va="center", fontsize=21.8, weight="bold", zorder=5)
    ax.text(.58, y + .26, "Nhóm 11  /  Global_active_power tại giờ t+1",
            va="center", fontsize=10.5, zorder=5)
    for x, fill, label in (
        (5.46, "#BBF592", "25.545 Train"),
        (7.06, "#FFDD61", "8.272 Test"),
    ):
        rounded_box(ax, x, y + .11, 1.49, .30, fill, radius=.15, zorder=3)
        ax.text(x + .745, y + .26, label, ha="center", va="center",
                fontsize=10.0, weight="bold", zorder=5)


def draw_footer(ax: Axes, width: float) -> None:
    rounded_box(ax, .24, .26, width - .48, 1.52, "#FFF5D9",
                border="#E9AB25", radius=.18, linewidth=1.0)
    rounded_box(ax, .42, 1.22, 3.57, .40, "#FFCF41", radius=.12, zorder=2)
    ax.add_patch(Polygon(
        [(.56, 1.51), (.66, 1.55), (.76, 1.51), (.76, 1.40),
         (.66, 1.32), (.56, 1.40)],
        closed=True, facecolor=NAVY, edgecolor="none", zorder=3,
    ))
    ax.plot([.61, .65, .71], [1.44, 1.40, 1.48],
            color="#FFCF41", linewidth=1.35, solid_capstyle="round", zorder=4)
    ax.text(.85, 1.42, "KIỂM SOÁT RÒ RỈ DỮ LIỆU",
            va="center", fontsize=10.3, weight="bold", zorder=4)
    ax.text(
        .45, 1.02,
        "Test bắt đầu từ nhãn 01/12/2009 00:00. Dòng có giờ gốc 30/11/2009 23:00 thuộc Test.\n"
        "Baseline và mô hình dùng chung tập dòng và cách chia.\n"
        "Chỉ dùng Train để fit tiền xử lý và chọn cấu hình. Test dùng để đánh giá một lần.",
        va="top", fontsize=10.8, linespacing=1.35,
    )
    ax.plot([10.63, 10.94, 11.10, 11.25, 11.48, 11.68, 11.84, 12.16],
            [.91, .91, 1.09, .65, 1.23, .79, .91, .91],
            color="#A65C00", linewidth=2.5, solid_capstyle="round")
    for center in ((10.63, .91), (12.16, .91)):
        ax.add_patch(Circle(center, .046, facecolor="#FFF5D9",
                            edgecolor="#A65C00", linewidth=1.6, zorder=3))


def main() -> None:
    output = ROOT / "figures" / "mo_hinh_figures"
    output.mkdir(parents=True, exist_ok=True)
    width, height = FIGURE_SIZE
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": "black",
                         "svg.fonttype": "none"}):
        fig = plt.figure(figsize=FIGURE_SIZE, facecolor="#FFFFFF")
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height),
                          aspect="equal")
        ax.set_axis_off()

        draw_header(ax, width, height - 1.32)

        top_y, bottom_y = 5.31, 2.15
        columns = [MARGIN + index * (CARD_WIDTH + GAP) for index in range(3)]
        positions = [(x, top_y) for x in columns] + [(x, bottom_y) for x in reversed(columns)]
        for y, panel, color, label in (
            (top_y, "#EDF7FF", "#00718D", "CHUẨN BỊ DỮ LIỆU"),
            (bottom_y, "#EEF2FB", "#6433B5", "HUẤN LUYỆN, ĐÁNH GIÁ VÀ DIỄN GIẢI"),
        ):
            rounded_box(ax, .24, y - .14, width - .48, CARD_HEIGHT + .46,
                        panel, radius=.19)
            label_y = y + CARD_HEIGHT + .17
            ax.add_patch(Circle((MARGIN + .07, label_y), .048, facecolor=color))
            ax.text(MARGIN + .20, label_y, label, va="center",
                    fontsize=10.0, weight="bold")

        for number, (position, step) in enumerate(zip(positions, STEPS), start=1):
            draw_step(ax, number, position, *step)

        top_mid = top_y + CARD_HEIGHT / 2
        bottom_mid = bottom_y + CARD_HEIGHT / 2
        turn_x = columns[2] + CARD_WIDTH / 2
        for (start, end), (accent, _, _) in zip(
            (
                ((columns[0] + CARD_WIDTH, top_mid), (columns[1], top_mid)),
                ((columns[1] + CARD_WIDTH, top_mid), (columns[2], top_mid)),
                ((turn_x, top_y), (turn_x, bottom_y + CARD_HEIGHT)),
                ((columns[2], bottom_mid), (columns[1] + CARD_WIDTH, bottom_mid)),
                ((columns[1], bottom_mid), (columns[0] + CARD_WIDTH, bottom_mid)),
            ),
            PALETTE,
        ):
            connect(ax, start, end, accent)

        draw_footer(ax, width)

        fig.savefig(output / "05_pipeline_overview.png", dpi=300)
        svg_path = output / "05_pipeline_overview.svg"
        fig.savefig(svg_path, metadata={"Date": None})
        plt.close(fig)

    # Matplotlib thêm khoảng trắng cuối dòng trong thuộc tính path của SVG.
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
