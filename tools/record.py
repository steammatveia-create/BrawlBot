"""Запись скриншотов, пока ты играешь сам: по ним делаются шаблоны экранов.
    .venv\\Scripts\\python tools\\record.py          — снимок раз в секунду (если экран изменился), F10 — стоп
    .venv\\Scripts\\python tools\\record.py --once   — один снимок
"""
import argparse
import sys
import threading
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import keyboard
import numpy as np

from bot.config import ROOT, load_config
from bot.screen import GameWindow
from bot.vision import save_image


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="сделать один снимок и выйти")
    parser.add_argument("--interval", type=float, default=1.0, help="секунд между снимками")
    parser.add_argument("--min-diff", type=float, default=3.0, help="насколько кадр должен отличаться от прошлого")
    parser.add_argument("--max-minutes", type=float, default=15, help="остановиться сама через N минут")
    args = parser.parse_args()

    cfg = load_config()
    win = GameWindow(cfg["window"]["title"], cfg["window"]["render_child"])
    win.find()
    out = ROOT / "recordings" / f"{datetime.now():%Y%m%d_%H%M%S}"
    stop = threading.Event()
    keyboard.add_hotkey("f10", stop.set)
    timer = threading.Timer(args.max_minutes * 60, stop.set)
    timer.daemon = True
    timer.start()
    print(f"Пишу в {out}. Нажми F10, чтобы остановить.", flush=True)

    prev, count = None, 0
    while not stop.is_set():
        frame = win.grab()
        if frame is not None:
            small = cv2.resize(frame, (160, 90)).astype(np.int16)
            if prev is None or np.abs(small - prev).mean() > args.min_diff:
                save_image(out / f"{count:04d}.png", frame)
                count += 1
                prev = small
        if args.once:
            break
        stop.wait(args.interval)
    print(f"Готово: {count} кадров в {out}", flush=True)


if __name__ == "__main__":
    main()
