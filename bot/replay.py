"""Автономная проверка зрения на записи. Без подключения к игре и ввода."""
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .combat import Combat
from .learned import Learned
from .trajectory import Motion
from .vision import save_image


def analyze(path, root, cfg, limit=90):
    path = Path(path)
    if not path.is_file() or path.suffix.lower() not in (".mp4", ".mkv", ".avi"):
        raise ValueError("Укажи путь к видео MP4, MKV или AVI")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 1 <= fps <= 240:
            raise ValueError("Не удалось открыть запись")
        c = Combat(cfg["combat"], None, root)
        c.apply_learned(Learned(root).colors)
        c.sight.name_path = None  # не перезаписывать ник по записи
        tracker = Motion()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder = root / "teach" / "frames"
        frames = saves = risks = visible = deaths = 0
        respawn = False
        next_save = next_risk = 0.
        elapsed = []
        stride = max(1, round(fps/20))
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            if abs(raw.shape[1]/raw.shape[0] - 16/9) > .04:
                raise ValueError("Нужна запись самой игры 16×9 без рамки рабочего стола")
            now = frames*stride/fps
            start = time.perf_counter()
            frame = cv2.resize(raw, (1280,720))
            view = c.sight.look(frame)
            visible += int(bool(view.me))
            deaths += int(view.respawn and not respawn)
            respawn = view.respawn
            small = cv2.resize(frame, (320,180), interpolation=cv2.INTER_AREA)
            incoming = tracker.update(small, view, now, c.shells)
            urgent = bool(incoming) and now >= next_risk
            if urgent:
                risks += 1
                next_risk = now + .25
            elapsed.append(1000*(time.perf_counter()-start))
            # Не импортируем лобби и личные данные из меню.
            if (saves < limit and view.me and not respawn and view.enemies
                    and (urgent or now >= next_save)):
                save_image(folder / f"combat_{stamp}_video_{frames:06d}.jpg", frame)
                next_save = now + 2.
                saves += 1
            frames += 1
            for _ in range(stride-1):
                if not cap.grab():
                    break
        if not frames:
            raise ValueError("В записи нет читаемых кадров")
        return (f"Кадров {frames}, свой боец найден на {visible}, вероятных угроз {risks}, "
                f"возвращений {deaths}. Зрение, медиана {np.median(elapsed):.1f} мс, "
                f"95-й процентиль {np.percentile(elapsed,95):.1f} мс. Для разметки сохранено {saves}.")
    finally:
        cap.release()
