"""Что бот выучил по разметке человека: дополнительные цвета стен, газа, кустов и кубов и кнопки незнакомых экранов.
learned.yaml пишет приложение обучения (bot/teach.py), а бот его только читает."""
import time

import cv2
import yaml

from . import ocr
from .log import log
from .vision import load_image

TEACH_TITLE = "Обучение бота"  # заголовок окна приложения: пока оно на переднем плане, бот не забирает фокус
BUTTON_MARGIN = 20   # кнопку ищем не дальше стольких пикселей от места, где её показали
BUTTON_SCORE = 0.85  # кнопка должна совпасть почти точно
SCREEN_SCORE = 0.5   # и весь экран должен быть похож: та же надпись на другом экране — не повод нажимать
SCREEN_SIZE = (160, 90)
PRESS_LIMIT = 5      # столько нажатий одной кнопки за PRESS_WINDOW секунд — значит, она не помогает
PRESS_WINDOW = 120.0
WAIT_SCORE = 0.85    # на таком экране показали ждать: весь экран должен совпасть почти точно


def screen_print(frame):
    """Маленький серый снимок экрана: по нему сравниваем экраны целиком."""
    return cv2.cvtColor(cv2.resize(frame, SCREEN_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def unsafe_text(text, never_words):
    """Покупка или улучшение: слова из never_words или цифры (цена). Такое бот не нажимает, даже если показали."""
    text = ocr.normalize(text)
    return any(ch.isdigit() for ch in text) or any(ocr.normalize(w) in text for w in never_words)


class Learned:
    def __init__(self, root):
        self.root = root
        self.path = root / "learned.yaml"
        self.stamp = None
        self.colors = {}   # класс -> [[нижняя граница HSV, верхняя], ...]
        self.buttons = []  # {press, box, image, screen}: press — нажимать, иначе — не нажимать
        self.waits = []    # экраны, на которых показали ничего не нажимать и ждать
        self.presses = {}  # номер кнопки -> когда её нажимали
        self.refresh()

    def refresh(self):
        """Перечитать файл, если его поменяли. True — поменяли."""
        stamp = self.path.stat().st_mtime if self.path.exists() else None
        if stamp == self.stamp:
            return False
        self.stamp = stamp
        data = (yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}) if stamp else {}
        self.colors = data.get("colors") or {}
        self.buttons = [self._load(b) for b in data.get("buttons") or []]
        self.buttons = [b for b in self.buttons if b]
        waits = [self.root / name for name in data.get("waits") or []]
        self.waits = [screen_print(load_image(path)) for path in waits if path.exists()]
        self.presses = {}
        return True

    def _load(self, button):
        try:
            return {"press": button["press"], "box": button["box"], "image": load_image(self.root / button["image"]),
                    "screen": screen_print(load_image(self.root / button["screen"]))}
        except FileNotFoundError:
            return None

    @staticmethod
    def _find(button, frame, gray):
        """Где эта кнопка на кадре (x, y) или None, если кадр не тот."""
        x1, y1, x2, y2 = button["box"]
        x0, y0 = max(x1 - BUTTON_MARGIN, 0), max(y1 - BUTTON_MARGIN, 0)
        area = frame[y0:y2 + BUTTON_MARGIN, x0:x2 + BUTTON_MARGIN]
        h, w = button["image"].shape[:2]
        if area.shape[0] < h or area.shape[1] < w:
            return None
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, button["image"], cv2.TM_CCOEFF_NORMED))
        if not score >= BUTTON_SCORE or not cv2.matchTemplate(gray, button["screen"], cv2.TM_CCOEFF_NORMED)[0, 0] >= SCREEN_SCORE:
            return None
        return x0 + x + w // 2, y0 + y + h // 2

    def to_press(self, frame):
        """Кнопка, которую показали на этом экране: (кнопка, x, y) или None. Не помогает — перестаём её нажимать."""
        if not any(b["press"] for b in self.buttons):
            return None
        gray, now = screen_print(frame), time.monotonic()
        for i, button in enumerate(self.buttons):
            if not button["press"]:
                continue
            pos = self._find(button, frame, gray)
            if pos is None:
                continue
            times = [t for t in self.presses.get(i, []) if now - t < PRESS_WINDOW]
            self.presses[i] = times
            if len(times) >= PRESS_LIMIT:
                if len(times) == PRESS_LIMIT:
                    log("Показанная кнопка не уводит с экрана: пока её не нажимаю")
                    times.append(now)
                continue
            return i, *pos
        return None

    def should_wait(self, frame):
        """На этом экране показали ничего не нажимать."""
        if not self.waits:
            return False
        gray = screen_print(frame)
        return any(cv2.matchTemplate(gray, w, cv2.TM_CCOEFF_NORMED)[0, 0] >= WAIT_SCORE for w in self.waits)

    def pressed(self, index):
        self.presses.setdefault(index, []).append(time.monotonic())

    def forbidden(self, frame, x, y):
        """Точка попадает в кнопку, которую показали как запретную."""
        gray = None
        for button in self.buttons:
            x1, y1, x2, y2 = button["box"]
            if button["press"] or not (x1 <= x <= x2 and y1 <= y <= y2):
                continue
            gray = screen_print(frame) if gray is None else gray
            if self._find(button, frame, gray):
                return True
        return False
