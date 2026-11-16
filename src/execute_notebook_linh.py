"""
Tạo và sửa ngày 15/11/2026.
Chạy notebook bằng Python/IPython, giữ output bảng/hình và traceback thật.
Dùng khi môi trường chưa cài nbconvert. Chỉ gọi với notebook đã rà phạm vi.
"""
import argparse
import ast
import base64
import contextlib
import io
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


class Capture:
    def __init__(self, buffer, log_file=None):
        self.buffer, self.log_file = buffer, log_file

    def write(self, value):
        self.buffer.write(value)
        if self.log_file:
            with self.log_file.open("a", encoding="utf-8") as stream:
                stream.write(value)
        return len(value)

    def flush(self):
        return None


def execute(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from IPython.core.interactiveshell import InteractiveShell
    InteractiveShell.instance()  # Tương thích get_ipython trong notebook hiện có.
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    output = []

    def display(value):
        output.append({
            "output_type": "display_data", "metadata": {},
            "data": {"text/plain": [str(value)],
                     **({"text/html": [value._repr_html_()]} if hasattr(value, "_repr_html_") else {})},
        })
        print(value.to_string() if hasattr(value, "to_string") else value)

    def show(*args, **kwargs):
        for number in plt.get_fignums():
            buffer = io.BytesIO()
            plt.figure(number).savefig(buffer, format="png", bbox_inches="tight", dpi=110)
            output.append({"output_type": "display_data", "metadata": {},
                           "data": {"image/png": base64.b64encode(buffer.getvalue()).decode()}})
        plt.close("all")

    plt.show = show
    namespace["display"] = display
    count = 0
    try:
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            count += 1
            cell["outputs"] = []
            cell["execution_count"] = count
            output = []
            source = "".join(cell["source"])
            buffer = io.StringIO()
            stamp = datetime.now(ZoneInfo("Asia/Bangkok")).isoformat()
            with contextlib.redirect_stdout(Capture(buffer, namespace.get("file_log"))), contextlib.redirect_stderr(Capture(buffer, namespace.get("file_log"))):
                tree = ast.parse(source)
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    final = tree.body.pop()
                    exec(compile(tree, str(path), "exec"), namespace)
                    value = eval(compile(ast.Expression(final.value), str(path), "eval"), namespace)
                    if value is not None:
                        display(value)
                else:
                    exec(compile(tree, str(path), "exec"), namespace)
            captured = buffer.getvalue()
            cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": captured.splitlines(keepends=True)}, *output]
            cell["metadata"]["execution"] = {"local_time": stamp, "runner": "src.execute_notebook_linh"}
            path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    except Exception as error:
        details = traceback.format_exc()
        cell["outputs"].append({"output_type": "error", "ename": type(error).__name__,
                                "evalue": str(error), "traceback": details.splitlines()})
        if namespace.get("file_log"):
            with namespace["file_log"].open("a", encoding="utf-8") as stream:
                stream.write(details)
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    print(f"Đã chạy {path.relative_to(ROOT)} | {count} ô code", file=sys.__stdout__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    execute(parser.parse_args().notebook.resolve())
