"""Экраны загрузки: заставка игры, поиск игроков, «Все команды друг против друга» с обратным отсчётом,
«Тройное столкновение», большая надпись BRAWL. На них нечего нажимать и нечему учить, надо просто подождать."""
import cv2

from . import ocr
from .vision import Template

DARK = 30  # кадр темнее этого — чёрная пауза между экранами


def _progress(frame):
    if frame.shape[:2] != (720, 1280):
        return False
    bar = cv2.cvtColor(frame[652:682, 484:795], cv2.COLOR_BGR2HSV)
    fill = cv2.inRange(bar, (2, 130, 165), (17, 255, 255))
    empty = cv2.inRange(bar, (155, 140, 35), (175, 255, 125))
    if cv2.countNonZero(fill | empty) < 0.93 * fill.size:
        return False
    # Крупные белые цифры процентов над полосой.
    label = cv2.cvtColor(frame[560:640, 540:740], cv2.COLOR_BGR2HSV)
    white = cv2.inRange(label, (0, 0, 205), (180, 70, 255))
    stats = cv2.connectedComponentsWithStats(white)[2]
    return sum(14 <= w <= 35 and 33 <= h <= 43 for x, y, w, h, area in stats[1:]) >= 2


class Loading:
    def __init__(self, cfg, root):
        self.words = [ocr.normalize(w) for w in cfg["words"]]
        self.templates = [Template(root / t["template"], t.get("threshold", 0.7), t.get("region")) for t in cfg["templates"]]

    def seen(self, frame):
        if frame.mean() < DARK or _progress(frame) or any(t.find(frame) for t in self.templates):
            return True
        text = ocr.normalize(" ".join(line.text for line in ocr.read(frame)))
        return any(w in text for w in self.words)
