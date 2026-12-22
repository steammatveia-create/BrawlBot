"""Управление касаниями в Android, без ввода в активное окно Windows."""
import math
import struct
import time
from contextlib import suppress

import cv2

from . import ocr
from .background import BackgroundError
from .controls import Controls

DIRECTIONS = {"up": (0, -1), "left": (-1, 0), "right": (1, 0), "down": (0, 1)}
BUTTONS = {"attack": (1140, 528), "super": (978, 572), "gadget": (1101, 657), "hypercharge": (964, 665)}
# Клавиатура LatinIME в BlueStacks Pie, кадр 1280×720.
ROWS = (("йцукенгшщзх", 52, 470), ("фывапролджэ", 52, 543), ("ячсмитьбю", 181, 617))
RU_KEYS = {ch: (x + 105 * i, y) for row, x, y in ROWS for i, ch in enumerate(row)}
RU_KEYS.update({" ": (702, 688), "ё": RU_KEYS["е"]})


def keyboard_layout(frame):
    # Пробел и галочка справа должны быть видны прежде, чем нажимать буквы.
    tick = cv2.cvtColor(frame[515:570, 1160:1240], cv2.COLOR_BGR2HSV)
    if cv2.countNonZero(cv2.inRange(tick, (75, 50, 90), (105, 255, 255))) < 250:
        return None
    for scale in (2, 3):
        for line in ocr.read(frame, (500, 659, 882, 716), scale=scale):
            label = ocr.normalize(line.text)
            if label == "РУССКИЙ":
                return "ru"
            if label in (ocr.normalize("QWERTY"), ocr.normalize("English")):
                return "en"
    return None


class TouchControls(Controls):
    """Палец 0 держит джойстик, палец 1 отвечает за умения и меню."""

    background = True

    def __init__(self, window, keys):
        super().__init__(window, keys)
        self.pointers = {}

    def _touch(self, finger, action, x, y):
        width, height = self.win.width, self.win.height
        px = max(0, min(width - 1, round(x * width / 1280)))
        py = max(0, min(height - 1, round(y * height / 720)))
        packet = struct.pack(">BBQiiHHHII", 2, action, finger, px, py, width, height,
                             0 if action == 1 else 65535, 0, 0)
        self.win.send(packet, release=action == 1)
        if action == 1:
            self.pointers.pop(finger, None)
        else:
            self.pointers[finger] = (x, y)

    def _up(self, finger):
        if finger in self.pointers:
            self._touch(finger, 1, *self.pointers[finger])

    def release_all(self):
        for finger in (1, 0):
            with suppress(BackgroundError):
                self._up(finger)
        self.pointers.clear()
        self.held.clear()

    def hold(self, actions):
        actions = set(actions)
        if actions == self.held:
            return
        dx = sum(DIRECTIONS[a][0] for a in actions)
        dy = sum(DIRECTIONS[a][1] for a in actions)
        length = math.hypot(dx, dy)
        if length:
            if 0 not in self.pointers:
                self._touch(0, 0, 165, 558)
                time.sleep(0.018)
            self._touch(0, 2, 165 + 108 * dx / length, 558 + 108 * dy / length)
        else:
            self._up(0)
        self.held = actions

    def _gesture(self, x, y, duration, end=None, steps=1):
        self._touch(1, 0, x, y)
        try:
            if end is None:
                time.sleep(duration)
            else:
                for i in range(1, steps + 1):
                    time.sleep(duration / (steps + 1))
                    self._touch(1, 2, x + (end[0] - x) * i / steps, y + (end[1] - y) * i / steps)
                time.sleep(duration / (steps + 1))
        finally:
            self._up(1)

    def _button(self, action):
        if action == "super":
            # Второй вариант расположения ульты у бойцов без гаджета.
            hsv = cv2.cvtColor(self.win.grab()[534:640, 940:1078], cv2.COLOR_BGR2HSV)
            gold = cv2.inRange(hsv, (8, 110, 135), (39, 255, 255))
            if cv2.countNonZero(gold[40:96, 72:128]) > cv2.countNonZero(gold[10:66, 10:66]):
                return 1040, 602
        return BUTTONS[action]

    def tap(self, action, duration=0.05):
        if action in DIRECTIONS:
            previous = self.held
            self.hold([action])
            try:
                time.sleep(duration)
            finally:
                self.hold(previous)
        else:
            self._gesture(*self._button(action), duration)

    def aim(self, action, me, target, hold=0.12):
        dx, dy = target[0] - me[0], target[1] - me[1]
        length = math.hypot(dx, dy)
        if length < 1:
            return self.tap(action)
        x, y = self._button(action)
        end = (x + 94 * dx / length, y + 94 * dy / length)
        self._gesture(x, y, max(hold, 0.1), end, 3)

    def press(self, key):
        self._check_gate()
        code = {"esc": 4, "enter": 66}[key]
        for action in (0, 1):
            self.win.send(struct.pack(">BBIII", 0, action, code, 0, 0), release=bool(action))

    def click_now(self, x, y):
        self._gesture(x, y, 0.075)

    def hold_at(self, x, y, seconds):
        self._check_gate()
        self._gesture(x, y, seconds)

    def drag(self, x1, y1, x2, y2, steps=20):
        self._check_gate()
        self._gesture(x1, y1, 0.02 * steps + 0.075, (x2, y2), steps)

    def type_text(self, text):
        self._check_gate()
        if text.isascii():
            data = text.encode("ascii")
            self.win.send(struct.pack(">BI", 1, len(data)) + data)
            return
        layout = keyboard_layout(self.win.grab())
        if layout == "en":
            self.click_now(300, 688)
            time.sleep(0.55)
        if keyboard_layout(self.win.grab()) != "ru":
            raise BackgroundError("Не вижу русскую клавиатуру Android. Включи русскую раскладку в BlueStacks.")
        try:
            for char in text.lower():
                self._check_gate()
                if char in RU_KEYS:
                    self.click_now(*RU_KEYS[char])
                elif char.isascii():
                    self.win.send(struct.pack(">BI", 1, 1) + char.encode())
                time.sleep(0.04)
        finally:
            if layout == "en" and keyboard_layout(self.win.grab()) == "ru":
                self.click_now(300, 688)
                time.sleep(0.35)
