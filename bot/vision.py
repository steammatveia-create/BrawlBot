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


class GiftTemplate(Template):
    """Коробка меняет цвет и размер при повышении редкости, лицо на звезде остаётся."""

    def __init__(self, path, threshold, region):
        super().__init__(path, threshold, region, scales=(0.90, 1.10))
        # Убираем края коробки из gift_badge.png. На разных уровнях
        # меняется даже цвет кольца вокруг лица. Канал V сохраняет контраст
        # глаз и улыбки независимо от оттенка упаковки.
        value = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)[:, :, 2]
        self.faces = []
        # При каждом повышении коробка увеличивается и поворачивается.
        # Во время анимации коробка качается в обе стороны.
        for angle, scales in ((5, (1.09, 1.0)), (10, (1.16, 1.21)), (16, (1.25, 1.32)), (22, (1.32, 1.4)),
                              (-6, (1.0, 1.09, 1.16, 1.24)), (-13, (1.09, 1.16, 1.24, 1.32)),
                              (-21, (1.24, 1.32, 1.4)), (0, (1.16, 1.25, 1.34, 1.44)),
                              (8, (1.3, 1.4)), (-9, (1.4, 1.5))):
            rotation = cv2.getRotationMatrix2D((69, 83), angle, 1.0)
            face = cv2.warpAffine(value, rotation, (123, 170), borderMode=cv2.BORDER_REPLICATE)[30:136, 22:116]
            # Ищем на уменьшенной копии, эта проверка вызывается и во время боя.
            self.faces.extend(cv2.resize(face, None, fx=k / 2, fy=k / 2, interpolation=cv2.INTER_AREA)
                              for k in scales)

    def find(self, frame):
        self.score = 0.0
        x0, y0, x1, y1 = self.region or (0, 0, frame.shape[1], frame.shape[0])
        crop = frame[y0:y1, x0:x1]
        if not crop.size:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gold = cv2.inRange(hsv, (6, 108, 148), (38, 255, 255))
        if cv2.countNonZero(gold) < 3000:
            return None
        pos = super().find(frame)
        if pos:
            return pos
        value = cv2.resize(hsv[:, :, 2], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        for face in self.faces:
            h, w = face.shape
            if h > value.shape[0] or w > value.shape[1]:
                continue
            match = cv2.matchTemplate(value, face, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(match)
            # Проверяем золотой фон именно в точке совпадения, а не где-то в кадре.
            badge = gold[2 * y:2 * (y + h), 2 * x:2 * (x + w)]
            if score >= max(0.84, self.threshold) and cv2.countNonZero(badge) >= 0.4 * badge.size:
                self.score = score
                return x0 + 2 * x + w, y0 + 2 * y + h
        return None
