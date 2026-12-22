"""Поиск окна BlueStacks и захват кадра игры."""
import ctypes

import cv2
import mss
import numpy as np
import pywintypes
import win32api
import win32con
import win32gui
import win32process

# Работаем в физических пикселях, иначе при масштабе Windows 125%+ координаты съезжают
ctypes.windll.shcore.SetProcessDpiAwareness(2)

# Все кадры приводятся к этому размеру, поэтому шаблоны и координаты не зависят от размера окна
BASE_W, BASE_H = 1280, 720


class GameWindow:
    def __init__(self, title, render_child):
        self.title = title
        self.render_child = render_child
        self.top = self.child = None
        self.rect = None  # (left, top, width, height) области игры на экране
        self._sct = None  # в фоновом режиме захват рабочего стола не нужен

    def find(self):
        """Окно BlueStacks: сначала по точному заголовку, потом любое окно, где в заголовке есть «BlueStacks»
        и внутри есть окно игры (на другом компьютере экземпляр может называться иначе)."""
        self.top = win32gui.FindWindow(None, self.title)
        if not self.top:
            found = []
            win32gui.EnumWindows(lambda h, _: found.append(h) if win32gui.IsWindowVisible(h)
                                 and "bluestacks" in win32gui.GetWindowText(h).lower() else None, None)
            found.sort(key=lambda h: not win32gui.FindWindowEx(h, 0, None, self.render_child))
            self.top = found[0] if found else None
        if not self.top:
            raise RuntimeError("Окно BlueStacks не найдено. Запусти BlueStacks с Brawl Stars.")
        self.child = win32gui.FindWindowEx(self.top, 0, None, self.render_child) or self.top

    def pid(self):
        """Номер процесса BlueStacks или None."""
        try:
            return win32process.GetWindowThreadProcessId(self.top)[1]
        except pywintypes.error:
            return None

    def grab_check(self):
        """Окно ещё на месте? Если закрыли — найти заново (RuntimeError, если BlueStacks не запущен)."""
        if not self.top or not win32gui.IsWindow(self.top):
            self.find()

    def grab(self):
        """Кадр игры BGR 1280x720 или None, если окно свёрнуто."""
        if not win32gui.IsWindow(self.top):
            self.find()
        if win32gui.IsIconic(self.top):
            return None
        l, t, r, b = win32gui.GetWindowRect(self.child)
        if r - l < 100 or b - t < 100:
            return None
        self.rect = (l, t, r - l, b - t)
        if self._sct is None:
            self._sct = mss.MSS()
        shot = self._sct.grab({"left": l, "top": t, "width": r - l, "height": b - t})
        img = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
        return cv2.resize(img, (BASE_W, BASE_H), interpolation=cv2.INTER_AREA)

    def to_screen(self, x, y):
        """Точка кадра 1280x720 -> координаты на экране."""
        l, t, w, h = self.rect
        return round(l + x * w / BASE_W), round(t + y * h / BASE_H)

    def is_foreground(self):
        return win32gui.GetForegroundWindow() == self.top

    @staticmethod
    def foreground_title():
        return win32gui.GetWindowText(win32gui.GetForegroundWindow())

    def activate(self):
        """Вывести BlueStacks на передний план. Windows разрешает это не любому процессу,
        но после нажатия Alt — разрешает."""
        try:
            if win32gui.IsIconic(self.top):
                win32gui.ShowWindow(self.top, win32con.SW_RESTORE)
            win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
            win32gui.SetForegroundWindow(self.top)
        except pywintypes.error:
            pass  # не вышло — попробуем позже или пользователь кликнет по окну сам
        finally:
            win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
