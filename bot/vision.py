"""Поиск шаблонов (кнопок и элементов интерфейса) на кадре."""
from pathlib import Path

import cv2
import numpy as np


def load_image(path):
    # imread/imwrite не умеют пути с кириллицей, поэтому через буфер
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Не удалось открыть картинку {path}")
    return img


def save_image(path, img, jpeg_quality=95):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if path.suffix.lower() == ".jpg" else []
    cv2.imencode(path.suffix, img, params)[1].tofile(str(path))


def in_ranges(hsv, ranges):
    """Маска пикселей, попавших хотя бы в один диапазон цвета [(нижняя граница, верхняя), ...]."""
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, lo, hi)
    return mask


class Template:
    def __init__(self, path, threshold=0.8, region=None, scales=()):
        self.img = load_image(path)
        self.variants = [self.img] + [cv2.resize(self.img, None, fx=k, fy=k) for k in scales]
        self.threshold = threshold
        self.region = region  # [x1, y1, x2, y2] — где искать: быстрее и меньше ложных срабатываний
        self.score = 0.0      # совпадение при последнем поиске, для отладки

    def find(self, frame):
        """Центр найденного шаблона (x, y) или None."""
        x0 = y0 = 0
        if self.region:
            x0, y0, x1, y1 = self.region
            frame = frame[y0:y1, x0:x1]
        self.score = 0.0
        for img in self.variants:
            h, w = img.shape[:2]
            if h > frame.shape[0] or w > frame.shape[1]:
                continue
            res = cv2.matchTemplate(frame, img, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            self.score = max(score, self.score)
            if score >= self.threshold:
                return x0 + x + w // 2, y0 + y + h // 2
        return None
