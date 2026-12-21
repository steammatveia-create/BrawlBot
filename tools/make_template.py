"""Вырезать шаблон из скриншота: выдели мышкой область и нажми Enter (C — отмена).
    .venv\\Scripts\\python tools\\make_template.py recordings\\20261029_120000\\0012.png results
Сохраняет templates/<имя>.png и печатает кусок, который нужно вставить в screens в config.yaml."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from bot.config import ROOT
from bot.screen import BASE_H, BASE_W
from bot.vision import load_image, save_image

PAD = 40  # насколько шире шаблона область поиска


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="скриншот из recordings или unknown")
    parser.add_argument("name", help="имя экрана, например results")
    args = parser.parse_args()

    img = cv2.resize(load_image(args.image), (BASE_W, BASE_H), interpolation=cv2.INTER_AREA)
    x, y, w, h = cv2.selectROI("Select template: Enter = save, C = cancel", img, showCrosshair=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        print("Отменено")
        return

    path = ROOT / "templates" / f"{args.name}.png"
    save_image(path, img[y:y + h, x:x + w])
    region = [max(x - PAD, 0), max(y - PAD, 0), min(x + w + PAD, BASE_W), min(y + h + PAD, BASE_H)]
    print(f"Сохранено: {path}\nДобавь в screens в config.yaml:\n")
    print(f"  - name: {args.name}\n"
          f"    template: templates/{args.name}.png\n"
          f"    region: {region}\n"
          f"    threshold: 0.8\n"
          f"    action: click   # или combat / wait\n")


if __name__ == "__main__":
    main()
