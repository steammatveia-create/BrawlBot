"""Запуск BlueStacks и Brawl Stars: при старте бота, если BlueStacks закрыт, и если игра зависла.
Путь к BlueStacks и имя экземпляра берутся из реестра и bluestacks.conf — на другом компьютере тоже."""
import re
import shutil
import subprocess
import time
import winreg
from pathlib import Path

from . import ocr
from .log import log
from .memory import system_free
from .menu import paste

PACKAGE = "com.supercell.brawlstars"
GAME_NAME, GAME_AUTHOR = "Brawl Stars", "Supercell"
BUTTONS = (800, 110, 1280, 215)  # кнопки на странице приложения в Play Store
HOME_WORDS = ("Поиск игр и приложений", "Все приложения", "Мои игры", "Коллекции")  # главный экран и магазин BlueStacks


def _reg(value):
    for key in (r"SOFTWARE\BlueStacks_nxt", r"SOFTWARE\WOW6432Node\BlueStacks_nxt"):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                return winreg.QueryValueEx(k, value)[0]
        except OSError:
            continue
    return None


class Launcher:
    def __init__(self, cfg, window, controls=None):
        self.cfg = cfg
        self.win = window
        self.ctl = controls
        install = cfg.get("bluestacks_path") or _reg("InstallDir") or r"C:\Program Files\BlueStacks_nxt"
        self.player = Path(install) / "HD-Player.exe"
        self.instance = cfg.get("bluestacks_instance") or self._find_instance()
        self.launched_at = -1e9

    def _find_instance(self):
        """Имя экземпляра BlueStacks (Pie64, Rvc64…): тот, у которого название окна как в config.yaml, иначе первый."""
        conf = Path(_reg("UserDefinedDir") or r"C:\ProgramData\BlueStacks_nxt") / "bluestacks.conf"
        try:
            text = conf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "Pie64"
        names = re.findall(r'^bst\.instance\.([^.]+)\.display_name="(.*)"', text, re.M)
        for inst, title in names:
            if title == self.win.title:
                return inst
        return names[0][0] if names else "Pie64"

    def available(self):
        return self.player.exists()

    def disk_free_gb(self):
        """Сколько места на диске, где BlueStacks хранит данные Android (и обычно файл подкачки)."""
        return shutil.disk_usage(_reg("UserDefinedDir") or r"C:\ProgramData").free / 1024 ** 3

    def launch_game(self):
        """Открыть Brawl Stars в BlueStacks; если BlueStacks не запущен — он запустится сам."""
        if not self.available():
            log(f"Не нашёл BlueStacks ({self.player}) — запусти его и Brawl Stars сам")
            return False
        log("Запускаю Brawl Stars в BlueStacks")
        self.launched_at = time.monotonic()
        subprocess.Popen([str(self.player), "--instance", self.instance, "--cmd", "launchApp", "--package", PACKAGE],
                         creationflags=subprocess.CREATE_NO_WINDOW)
        return True

    def on_home_screen(self, frame):
        """На экране главный экран BlueStacks (игра закрыта или не установлена)?"""
        words = [ocr.normalize(w) for w in HOME_WORDS]
        if any(w in ocr.normalize(line.text) for line in ocr.read(frame, (0, 0, 1280, 160)) for w in words):
            return True
        # Play Store: нижнее меню «Игры, Приложения, Поиск, Книги»
        return any(ocr.normalize("Книги") in ocr.normalize(line.text) for line in ocr.read(frame, (900, 670, 1280, 720)))

    def booting(self):
        """Только что запустили: идёт загрузка BlueStacks и его магазина — по экрану нельзя тапать."""
        return time.monotonic() - self.launched_at < self.cfg["boot_wait"]

    def wait_for_memory(self, should_stop=lambda: False):
        """Не запускать BlueStacks, пока памяти мало: иначе завис весь компьютер, как в ночь на 30.10."""
        need = self.cfg["min_free_to_start_gb"]
        while system_free()[1] < need and not should_stop():
            log(f"Свободно {system_free()[1]:.1f} ГБ памяти, для запуска BlueStacks нужно {need} ГБ — жду")
            time.sleep(60)

    def ensure_window(self, timeout=180, should_stop=lambda: False):
        """Найти окно BlueStacks; если его нет — запустить BlueStacks с игрой и дождаться окна."""
        try:
            self.win.find()
            return True
        except RuntimeError:
            pass
        self.wait_for_memory(should_stop)
        if should_stop() or not self.launch_game():
            return False
        end = time.monotonic() + timeout
        while time.monotonic() < end and not should_stop():
            time.sleep(3)
            try:
                self.win.find()
                if self.win.grab() is not None:
                    log("BlueStacks запущен, жду загрузки игры")
                    time.sleep(10)
                    self.win.activate()
                    return True
            except RuntimeError:
                continue
        log("BlueStacks так и не открылся")
        return False

    # --- установка игры ---

    def _find(self, words, region=None, timeout=5.0):
        """Ждать на экране строку с одним из слов; строка (с координатами) или None."""
        words = [ocr.normalize(w) for w in words]
        end = time.monotonic() + timeout
        while True:
            frame = self.win.grab()
            for line in (ocr.read(frame, region) if frame is not None else ()):
                if any(w in ocr.normalize(line.text) for w in words):
                    return line
            if time.monotonic() >= end:
                return None
            time.sleep(0.5)

    def _to_home(self):
        """Выйти на главный экран BlueStacks с папкой «Системные приложения»."""
        for _ in range(6):
            if self._find(("Все приложения",), (0, 100, 500, 160), timeout=1.5):
                return True
            tab = self._find(("Мои игры",), (100, 0, 400, 60), timeout=0.5)  # магазин BlueStacks
            if tab:
                self.ctl.click(tab.x, tab.y)
            else:
                self.ctl.press("esc")
            time.sleep(1.5)
        return False

    def install_game(self, should_stop=lambda: False):
        """Brawl Stars нет в BlueStacks: Системные приложения -> Play Store -> поиск -> «Установить» -> «Открыть».
        Жмёт только эти кнопки и только на странице Brawl Stars от Supercell. Цены и покупки не трогает,
        в аккаунт Google не входит. True — игра открыта."""
        log("Brawl Stars нет в BlueStacks — ставлю из Play Store")
        if not self._to_home():
            log("Не получилось выйти на главный экран BlueStacks")
            return False
        folder = self._find(("Систем", "System"), (150, 215, 420, 260))
        if not folder:
            log("Не нашёл «Системные приложения»")
            return False
        self.ctl.click(folder.x, folder.y - 55)
        store = self._find(("Store",), (400, 310, 900, 390))
        if not store:
            log("Не нашёл Play Store в системных приложениях")
            self.ctl.press("esc")
            return False
        self.ctl.click(store.x, store.y - 42)
        if not self._find(("Поиск",), (700, 670, 900, 720), timeout=30):
            if self._find(("Войти", "Sign in"), timeout=1):
                log("Play Store просит войти в аккаунт Google. Войди сам, потом запусти бота снова")
            else:
                log("Play Store не открылся")
            return False
        self.ctl.click(800, 665)
        time.sleep(2)
        self.ctl.click(270, 70)
        time.sleep(1.5)
        paste(GAME_NAME)
        time.sleep(0.8)
        self.ctl.press("enter")
        # страница игры: название и разработчик сверху, кнопка справа
        title = self._find((GAME_NAME,), (100, 120, 600, 165), timeout=15)
        author = self._find((GAME_AUTHOR,), (100, 160, 600, 200), timeout=3)
        if not title or not author:
            log("В Play Store не нашлась страница Brawl Stars от Supercell")
            return False
        return self._press_install(should_stop)

    def _press_install(self, should_stop):
        """На странице игры: «Установить» или «Обновить», дождаться и нажать «Открыть»."""
        pressed = 0
        started = time.monotonic()
        said = 0
        while time.monotonic() - started < self.cfg["install_timeout"] * 60 and not should_stop():
            frame = self.win.grab()
            lines = ocr.read(frame, BUTTONS) if frame is not None else []
            texts = {ocr.normalize(l.text): l for l in lines if not any(ch.isdigit() for ch in l.text)}
            status = " ".join(l.text for l in ocr.read(frame, (160, 160, 700, 190))) if frame is not None else ""
            busy = any(w in t for t in texts for w in (ocr.normalize("Отмена"), ocr.normalize("Отменить"))) \
                or any(w in ocr.normalize(status) for w in (ocr.normalize("Установка"), ocr.normalize("Подождите"), "%"))
            for t, line in texts.items():
                if any(w in t for w in (ocr.normalize("Открыть"), ocr.normalize("Играть"))) and not busy:
                    log("Brawl Stars установлен, открываю")
                    self.ctl.click(line.x, line.y)
                    self.launched_at = time.monotonic()
                    return True
                if any(w in t for w in (ocr.normalize("Установить"), ocr.normalize("Обновить"))) and not busy:
                    if pressed >= 3:
                        log("Нажал «Установить» 3 раза, загрузка не началась")
                        return False
                    log(f"Нажимаю «{line.text}»")
                    self.ctl.click(line.x, line.y)
                    pressed += 1
                    time.sleep(8)
                    break
            if time.monotonic() - said > 60:
                said = time.monotonic()
                log(f"Устанавливается: {status or 'ждём'}")
            time.sleep(3)
        if not should_stop():
            log("Установка не закончилась вовремя")
        return False

    def _running(self):
        out = subprocess.run(["tasklist", "/fi", "imagename eq HD-Player.exe", "/nh"], capture_output=True,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout  # байты: кодировка у tasklist своя
        return b"HD-Player" in out

    def close(self):
        """Закрыть BlueStacks штатно: Android успевает записать данные на диск. Принудительно — только если не вышло:
        из-за резких выключений можно потерять данные Android."""
        subprocess.run(["taskkill", "/im", "HD-Player.exe"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        end = time.monotonic() + 40
        pressed = False
        while time.monotonic() < end and self._running():
            time.sleep(2)
            frame = self.win.grab() if not pressed else None
            if frame is None or self.ctl is None:
                continue
            for line in ocr.read(frame, (300, 150, 980, 620)):  # окно «Закрыть BlueStacks App Player»
                if ocr.normalize(line.text) == ocr.normalize("Закрыть"):
                    self.ctl.click(line.x, line.y)
                    pressed = True
                    break
        if self._running():
            log("BlueStacks не закрылся сам — закрываю принудительно")
            subprocess.run(["taskkill", "/f", "/im", "HD-Player.exe"], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        time.sleep(5)

    def restart(self, reason, should_stop=lambda: False):
        """Закрыть BlueStacks и запустить заново вместе с игрой."""
        log(f"{reason} — перезапускаю BlueStacks")
        self.close()
        return self.ensure_window(should_stop=should_stop)
