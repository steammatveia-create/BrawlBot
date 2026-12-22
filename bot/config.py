import json
import sys
from pathlib import Path

import yaml

# Папка бота: рядом с run.py, а в собранном .exe — рядом с самим .exe (config.yaml, templates, логи)
ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent


def load_config(path=ROOT / "config.yaml"):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    flag = path.with_name("background.json")
    if flag.exists():
        value = json.loads(flag.read_text(encoding="utf-8"))
        if not isinstance(value, bool):
            raise ValueError("В background.json должно быть true или false")
        cfg["background"] = value
    return cfg


def set_background(enabled, folder=ROOT):
    flag = folder / "background.json"
    temp = flag.with_suffix(".tmp")
    temp.write_text(json.dumps(bool(enabled)), encoding="utf-8")
    temp.replace(flag)
