"""
Tạo và sửa ngày 15/11/2026.
Trích số thật từ log, CSV và output notebook lịch sử cho bảng nguồn chương 5.5-6.
"""
import io
import json
import re
import subprocess
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_REF = "a38f2f8"
TODAY = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%d/%m/%Y")
HEADER = ["STT", "Con số", "Ý nghĩa", "Xuất hiện ở đâu", "Sinh ra từ",
          "Mã EXP hoặc file log", "Người ghi", "Ngày"]


class HtmlTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = ""

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(self.cell.strip())
            self.cell = None
        if tag == "tr" and self.row:
            self.rows.append(self.row)


def main():
    records = []

    def append(value, meaning, location, source, evidence):
        if pd.notna(value) and isinstance(value, (int, float, np.number)):
            records.append([len(records) + 1, float(value), meaning, location, source, evidence, "Linh", TODAY])

    log_path = ROOT / "logs/experiment_log.xlsx"
    log = pd.read_excel(log_path, sheet_name="Experiment_Log")
    current_ids = [f"EXP-{i:03d}" for i in [*range(1, 7), *range(11, 14), *range(15, 23)]]
    for _, row in log.loc[log.ID.isin(current_ids)].iterrows():
        for metric in ["RMSE", "MAE", "R²", "Thời gian chạy (s)"]:
            append(row[metric], f"{row['Mô hình']} / {row['Tập đánh giá']} / {metric}",
                   "Chương 6, bảng so sánh và phần kết luận RQ3",
                   f"logs/experiment_log.xlsx / Experiment_Log / {row.ID} / {metric}", row.ID)

    for path in [
        ROOT / "data/processed/bang_train_cv_test_rmse.csv",
        ROOT / "data/processed/day6_fold_rmse_cv_train.csv",
        ROOT / "data/processed/day6_fold_paired_diff.csv",
        ROOT / "data/processed/day6_test_vs_cv_difficulty.csv",
        *sorted((ROOT / "thi_nghiem/baseline").glob("*.csv")),
    ]:
        frame = pd.read_csv(path)
        for index, row in frame.iterrows():
            labels = [f"{col}={row[col]}" for col in frame if frame[col].dtype == object
                      and pd.notna(row[col]) and col != "file_log"]
            for col in frame.select_dtypes(include="number"):
                append(row[col], " / ".join(labels[:2] + [col]),
                       "5.5 và 6.1, 6.3, 6.8, 6.9",
                       f"{path.relative_to(ROOT).as_posix()} / dòng dữ liệu {index+1} / {col}",
                       row.get("file_log", str(path.relative_to(ROOT))))

    # The old notebook contains the Test tables already displayed in the report.
    original = subprocess.check_output(
        ["git", "show", f"{HISTORICAL_REF}:notebooks/06_phan_tich_sai_so.ipynb"], cwd=ROOT
    )
    notebook = json.loads(original)
    for cell_index, cell in enumerate(notebook["cells"], 1):
        for output_index, output in enumerate(cell.get("outputs", []), 1):
            html = output.get("data", {}).get("text/html", [])
            if not html:
                continue
            parser = HtmlTable()
            parser.feed("".join(html))
            if not parser.rows:
                continue
            columns = parser.rows[0]
            for row_index, values in enumerate(parser.rows[1:], 1):
                for column_index, value in enumerate(values):
                    if column_index == 0 or not re.fullmatch(r"-?\d+(?:\.\d+)?", value):
                        continue
                    column = columns[column_index] if column_index < len(columns) else str(column_index)
                    append(float(value), f"Output lịch sử / {values[0]} / {column}",
                           "6.5–6.9, các bảng sai số Test gốc",
                           f"{HISTORICAL_REF}:notebooks/06_phan_tich_sai_so.ipynb / ô {cell_index} / output {output_index} / dòng {row_index}",
                           "Output đã lưu trước lượt cuối kỳ")

    from src.split import TARGET, WARMUP_ROWS, feature_columns, load_model_data, time_split
    data = load_model_data(ROOT / "data/processed/features.csv")
    train, test = time_split(data)
    for value, label in [(len(data), "Số dòng dùng chung"), (len(train), "Số dòng Train"),
                         (len(test), "Số dòng Test"), (WARMUP_ROWS, "Dòng warm-up"),
                         (len(feature_columns(data)), "Số đặc trưng")]:
        append(value, label, "5.5, Bảng 5.2 và 5.6", "src/split.py / load_model_data và time_split",
               "Log notebook 04_naive_t1_Linh, dòng n_train và n_features")
    folder = ROOT / "thi_nghiem"
    folder.mkdir(exist_ok=True)
    pd.DataFrame(records, columns=HEADER).to_csv(
        folder / "nguon_so_lieu_Linh.csv", index=False, encoding="utf-8-sig"
    )
    (folder / "nguon_so_lieu_Linh.json").write_text(
        json.dumps({"headers": HEADER, "rows": records}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"Đã trích {len(records)} dòng nguồn.")


if __name__ == "__main__":
    main()
