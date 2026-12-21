from datetime import datetime

from .config import ROOT

LOG_DIR = ROOT / "logs"


def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    try:  # и в файл logs/ГГГГММДД.log, чтобы история не пропадала после закрытия окна
        LOG_DIR.mkdir(exist_ok=True)
        with open(LOG_DIR / f"{datetime.now():%Y%m%d}.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
