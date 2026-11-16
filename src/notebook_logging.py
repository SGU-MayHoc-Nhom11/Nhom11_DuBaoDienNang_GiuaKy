"""
Ghi console theo PL1 bản 2, giữ cơ chế echo của ipykernel.
"""
import logging
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


class ConsoleAndFile:
    def __init__(self, console, stream):
        self.console, self.stream = console, stream

    def write(self, value):
        self.console.write(value)
        self.stream.write(value)
        return len(value)

    def flush(self):
        self.console.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def start_log(root: Path, notebook: str, author: str = "Linh"):
    """Gọi ở ô đầu notebook. Mỗi lần chạy tạo một tệp log riêng."""
    folder = root / "logs"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%Y-%m-%d_%H%M%S_%f")
    path = folder / f"{stamp}_{notebook}.log"
    stream = path.open("a", encoding="utf-8", buffering=1)
    for name in ("stdout", "stderr"):
        console = getattr(sys, name)
        if hasattr(console, "echo"):
            console.echo = stream
        else:
            if isinstance(console, ConsoleAndFile):
                console = console.console
            setattr(sys, name, ConsoleAndFile(console, stream))
    logger = logging.getLogger(notebook)
    logger.setLevel(logging.INFO)
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    logger.info("Notebook=%s | người chạy=%s | log=%s", notebook, author, path.relative_to(root))
    return logger, path
