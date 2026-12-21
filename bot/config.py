import sys
from pathlib import Path

import yaml

# Папка бота: рядом с run.py, а в собранном .exe — рядом с самим .exe (config.yaml, templates, логи)
ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent


def load_config(path=ROOT / "config.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
