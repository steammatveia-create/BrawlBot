"""Ввод в BlueStacks: клавиши раскладки для боя и клики мышью для меню."""
import time

import pydirectinput
import win32api
import win32con

pydirectinput.PAUSE = 0  # по умолчанию библиотека засыпает на 0.1 с после каждого нажатия


class BotStopped(BaseException):
    """Нажали стоп, пока бот был занят в меню. BaseException — чтобы её не поймал ни один обработчик ошибок по пути."""


class Controls:
    def __init__(self, window, keys):
        self.win = window
        self.keys = keys  # действие -> клавиша, например "attack" -> "space"
        self.held = set()
        self.before_click = None  # что проверить перед кликом: окно поверх экрана перехватит его (см. Bot._close_popup)
        self.gate = None  # что проверить перед действием в меню: не нажали ли паузу или стоп (см. Bot._gate)

    def has(self, action):
        return bool(self.keys.get(action))

    def hold(self, actions):
        """Держать нажатыми клавиши ровно этих действий, остальные отпустить."""
        want = {self.keys[a] for a in actions}
        for key in self.held - want:
            pydirectinput.keyUp(key)
        for key in want - self.held:
            pydirectinput.keyDown(key)
        self.held = want

    def tap(self, action, duration=0.05):
        key = self.keys[action]
        pydirectinput.keyDown(key)
        time.sleep(duration)
        pydirectinput.keyUp(key)

    def aim(self, action, me, target, hold=0.12):
        """Прицельный выстрел: курсор туда, где цель относительно бойца, зажать кнопку прицела и отпустить.
        В раскладке BlueStacks атака и супер — «MOBA-навыки»: направление берётся от центра экрана к курсору,
        поэтому смещение цели от бойца откладываем от центра экрана (боец не всегда в центре — у края карты)."""
        key = self.keys.get(f"aim_{action}")
        if not key:
            self.tap(action)
            return
        x = min(max(640 + target[0] - me[0], 5), 1275)
        y = min(max(360 + target[1] - me[1], 5), 715)
        win32api.SetCursorPos(self.win.to_screen(round(x), round(y)))
        if key == "rbutton":
            win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTDOWN, 0, 0)
            time.sleep(hold)
            win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTUP, 0, 0)
        else:
            pydirectinput.keyDown(key)
            time.sleep(hold)
            pydirectinput.keyUp(key)

    def _check_gate(self):
        if self.gate:
            self.gate()

    def press(self, key):
        """Нажать клавишу по имени (esc — «назад» Android в BlueStacks)."""
        self._check_gate()
        pydirectinput.press(key)

    def click(self, x, y):
        """Клик по точке кадра 1280x720."""
        self._check_gate()
        if self.before_click and self.before_click(x, y) is False:
            return
        self.click_now(x, y)

    def click_now(self, x, y):
        """Клик без проверки окон поверх экрана."""
        win32api.SetCursorPos(self.win.to_screen(x, y))
        time.sleep(0.05)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0)
        time.sleep(0.08)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)

    def hold_at(self, x, y, seconds):
        """Зажать точку кадра 1280x720 на несколько секунд (кнопки, которые надо удерживать)."""
        self._check_gate()
        win32api.SetCursorPos(self.win.to_screen(x, y))
        time.sleep(0.05)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0)
        time.sleep(seconds)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)

    def drag(self, x1, y1, x2, y2, steps=20):
        """Протянуть мышью от точки к точке кадра 1280x720 (прокрутка списков)."""
        self._check_gate()
        win32api.SetCursorPos(self.win.to_screen(x1, y1))
        time.sleep(0.05)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0)
        for i in range(1, steps + 1):
            x, y = x1 + (x2 - x1) * i / steps, y1 + (y2 - y1) * i / steps
            win32api.SetCursorPos(self.win.to_screen(round(x), round(y)))
            time.sleep(0.02)
        time.sleep(0.2)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)

    def release_all(self):
        self.hold(())
