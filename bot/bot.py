"""Главный цикл: узнать экран -> нажать нужную кнопку в меню или драться, если идёт бой."""
import ctypes
import os
import threading
import time
import winsound
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import numpy as np
import pydirectinput
import win32api

from . import ocr, review
from .background import AndroidWindow, BackgroundError, LinkLost, StaleFrame
from .bluestacks import read_keys
from .combat import Combat
from .controls import BotStopped, Controls
from .launcher import Launcher
from .learned import BUTTON_MARGIN, TEACH_TITLE, Learned, unsafe_text
from .loading import Loading
from .log import log
from .memory import process_gb, system_free, top_processes
from .menu import Menu
from .roster import Roster, catalog
from .screen import GameWindow
from .tasks import Tasks
from .touch import TouchControls
from .vision import GiftTemplate, Template, save_image


DETECT_EVERY = 0.5
SCREEN_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="screens") if (os.cpu_count() or 1) >= 4 else None
RELOAD_GRACE = 3.0  # после нажатия «Перезагрузить» на экране ещё виден старый кадр боя
POPUP_CLOSING = 1.0  # сколько секунд закрывается окно поверх экрана
SAME_SCREEN = 6.0    # средняя разница маленьких снимков меньше этого — тот же экран
UNKNOWN_SHOWN = 300  # больше снимков незнакомых экранов в окно обучения не класть
FIGHT_SHOT_EVERY = 15.0  # кадр боя в окно обучения — раз в столько секунд: там должна быть карта, на которой бот играет сейчас
FIGHT_SHOTS = 1000   # столько неразмеченных кадров боя хранить (около 250 МБ): самые старые уступают место новым
AWAKE_END, AWAKE_RUN = 0x80000000, 0x80000003  # пока бот играет, Windows не усыпляет компьютер и не гасит экран; настройки не меняются


def _vk(name):
    """Код клавиши Windows по имени из config.yaml: f1…f12 или одна буква/цифра."""
    name = name.lower()
    if name.startswith("f") and name[1:].isdigit():
        return 0x6F + int(name[1:])  # VK_F1 = 0x70
    return ord(name.upper())


def _sound(*notes):
    """Короткий сигнал: окно бота часто закрыто игрой, а клавиша должна быть слышна."""
    for frequency in notes:
        winsound.Beep(frequency, 110)


class ConnectionLost(Exception):
    """Прервать текущую последовательность действий и заново определить экран."""


RECONNECT_DIALOGS = {
    "reload": ("Отключение из-за неактивности", "Перезагрузить"),
    "relogin": ("Подключение прервано", "Повторный вход"),
}


def _dialog_panel(frame):
    """Быстрая проверка тёмно-серой панели до обработки боя."""
    sample = frame[300:426:6, 412:856:6]
    return bool(sample.size and cv2.inRange(sample, (54, 54, 54), (78, 78, 78)).mean() >= 180)


def reconnect_button(frame, name=None):
    """Сверить заголовок и кнопку одного диалога при другом масштабе шрифта Android."""
    if not _dialog_panel(frame):
        return None
    lines = ocr.read(frame, (250, 200, 1030, 560))
    labels = [(ocr.normalize(line.text), line) for line in lines]
    for kind, (title, action) in RECONNECT_DIALOGS.items():
        if name is not None and kind != name:
            continue
        head = next((line for text, line in labels if text == ocr.normalize(title)), None)
        if head is None:
            continue
        for label, button in labels:
            if label == ocr.normalize(action) and 45 <= button.y - head.y <= 200 and abs(button.x - head.x) < 160:
                return button.x, button.y
    return None


def find_popup(lines, popups):
    """Окно поверх экрана (popups в config.yaml) и строка с кнопкой, которую в нём нажать, или (None, None)."""
    text = ocr.normalize(" ".join(line.text for line in lines))
    for popup in popups:
        if ocr.normalize(popup["title"]) in text:
            word = ocr.normalize(popup["button"])
            button = next((line for line in lines if word in ocr.normalize(line.text)), None)
            if button:
                return popup, button
    return None, None


class Screen:
    """Экран игры, который узнаём по шаблону, и что на нём делать (action в config.yaml)."""

    def __init__(self, cfg, root):
        self.name = cfg["name"]
        self.action = cfg.get("action", "wait")
        if self.name == "daily_wins" and self.action == "swipe":
            self.action = "click"  # исправляем старый config.yaml из 1.0.2
        self.cooldown = cfg.get("cooldown", 3)
        self.click_at = cfg.get("click_at")
        self.save_to = cfg.get("save_to")  # папка, куда сохранять снимок каждый раз, когда экран появился
        self.tap_unknown_after = cfg.get("tap_unknown_after", 0)  # сколько секунд после клика тапать незнакомые экраны
        self.hold_time = cfg.get("hold_time", 0)  # action: hold — сколько секунд удерживать
        self.wait_first = cfg.get("wait_first", 0)  # action: click — нажать, только если экран держится столько секунд
        args = root / cfg["template"], cfg.get("threshold", 0.8), cfg.get("region")
        self.template = GiftTemplate(*args) if self.name == "holiday_gift" else Template(
            *args, prefilter=self.action != "combat")


class LowMemory(BackgroundError):
    """Дождаться освобождения памяти без перезапуска эмулятора."""


class Bot:
    deadline = float("inf")

    def __init__(self, cfg, root, dry=False):
        self.background = cfg.get("background", False)
        if self.background:
            # Не запускать и не закрывать окна Windows, пока пользователь работает.
            cfg = dict(cfg, refocus=False, launch=dict(cfg["launch"], auto=False, restart_every_hours=0))
        self.cfg = cfg
        self.root = root
        self.dry = dry
        window, controls = (AndroidWindow, TouchControls) if self.background else (GameWindow, Controls)
        self.win = window(cfg["window"]["title"], cfg["window"]["render_child"])
        keys = dict(cfg["keys"])
        if not self.background and cfg.get("read_bluestacks_keys", True):
            keys.update(read_keys())  # раскладка этого компьютера важнее config.yaml
        self.ctl = controls(self.win, keys)
        self.ctl.before_click = self._close_popup
        self.ctl.gate = self._gate
        self.combat = Combat(cfg["combat"], self.ctl, root, cfg["classes"], cfg["brawlers"])
        self.learned = Learned(root)
        self.combat.apply_learned(self.learned.colors)
        self.combat.locator.mode = cfg["game_mode"]
        self.screens = [Screen(s, root) for s in cfg["screens"]]
        if not any(s.action == "combat" for s in self.screens):
            log("ВНИМАНИЕ: в config.yaml нет экрана с action: combat, бот не узнает начало боя")

        self.running = True
        self.paused = False
        self.waiting_focus = False
        self.teaching = False  # на переднем плане окно обучения: человек размечает снимки, фокус не забираем
        self.focus_tried = 0.0  # когда последний раз пытались сами вернуть фокус на BlueStacks
        self.in_combat = False
        self.interrupted_match = False  # при возврате в тот же бой не прибавлять ещё один матч
        self.combat_seen = 0.0
        self.shown = (None, time.monotonic())  # какой экран вне боя на виду и с какого момента
        self.last_click = {}
        self.last_sample = 0.0
        self.last_shot = 0.0  # когда снимали бой для окна обучения
        self.matches = 0
        self.pending_review = None
        self.menu = Menu(cfg["menu"], root, self.win, self.ctl, catalog(cfg).values())
        self.roster = Roster(root / "roster.json")
        self.tasks = Tasks(cfg, root, self.menu, self.combat, self.roster)
        self.tap_unknown_until = 0.0  # до какого времени тапать незнакомые экраны (призы после Старр Дропа)
        self.unknown_since = time.monotonic()  # с какого момента на экране нет ничего знакомого
        u = cfg["unknown_screen"]
        self.loading = Loading(u["loading"], root)
        self.close_x =Template(root / u["close_x"]["template"], u["close_x"].get("threshold", 0.8))
        hk = cfg["hotkeys"]
        self.hotkeys = {_vk(hk["pause"]): self.toggle_pause}
        self.hotkeys.update({_vk(key): self.stop for key in ([hk["stop"]] if isinstance(hk["stop"], str) else hk["stop"])})
        self.keys_down = {}
        self.launcher = Launcher(cfg["launch"], self.win, self.ctl)
        self.relaunched = 0.0  # когда последний раз открывали игру заново из-за незнакомого экрана
        self.home_launches = 0  # сколько раз подряд открывали игру с главного экрана BlueStacks, и она не открылась
        self.restart_self = False  # самому боту пора перезапуститься: память процесса разрослась
        self.last_detect = 0.0
        self.mem_checked = self.mem_logged = self.disk_checked = 0.0
        self.waiting_login = False  # на экране окно входа в аккаунт: бот ждёт человека
        self.login_checked = 0.0
        self.unknown_prints = deque(maxlen=100)  # незнакомые экраны, которые уже показали в окне обучения
        self.bluestacks_since = time.monotonic()
        self.stop_file = root / "STOP"
        self.stop_file.unlink(missing_ok=True)  # остался от прошлой остановки

    def toggle_pause(self):
        self.paused = not self.paused
        log("Пауза" if self.paused else "Продолжаю")
        _sound(600) if self.paused else _sound(900)

    def stop(self):
        if self.running:
            self.running = False
            log("Останавливаюсь")
            _sound(900, 600)

    def _watch_keys(self):
        """Горячие клавиши и файл STOP — в своём потоке: бот может надолго уйти в меню, а клавиша должна работать всегда.
        Клавиши опрашиваются напрямую (GetAsyncKeyState): глобальные перехватчики клавиатуры не видят нажатий,
        пока в фокусе BlueStacks."""
        while self.running:
            for vk, action in self.hotkeys.items():
                down = bool(win32api.GetAsyncKeyState(vk) & 0x8000)
                if down and not self.keys_down.get(vk):
                    action()
                self.keys_down[vk] = down
            if self.stop_file.exists():  # его создаёт «СТОП.bat»
                self.stop_file.unlink(missing_ok=True)
                log("Нажат «СТОП.bat»")
                self.stop()
            time.sleep(0.03)

    def _gate(self):
        """Перед каждым действием в меню: на паузе подождать, после стопа прервать всё, что бот делал."""
        if self.paused:
            self.ctl.release_all()
        while self.paused and not self._should_stop():
            time.sleep(0.05)
        if self._should_stop():
            raise BotStopped

    def _should_stop(self):
        return not self.running or time.monotonic() >= self.deadline

    def _check_disk(self, now):
        """Диск почти кончился — штатно закрыть BlueStacks и остановиться: при полном диске Android теряет данные."""
        if now - self.disk_checked < 15:
            return
        self.disk_checked = now
        free = self.launcher.disk_free_gb()
        if free < self.cfg["memory"]["min_disk_gb"]:
            if self.background:
                raise BackgroundError("Освободи место на диске с BlueStacks.")
            log(f"На диске с BlueStacks осталось {free:.1f} ГБ — закрываю BlueStacks и останавливаюсь. Освободи диск")
            self.ctl.release_all()
            self.launcher.close()
            self.running = False

    def _check_memory(self, now):
        """Раз в минуту смотрим память. Мало — перезапускаем BlueStacks, пока не завис весь компьютер."""
        if now - self.mem_checked < 60:
            return
        self.mem_checked = now
        m = self.cfg["memory"]
        ram, total = system_free()
        player, own = process_gb(self.win.pid()), process_gb()
        if now - self.mem_logged >= m["log_every_minutes"] * 60:
            self.mem_logged = now
            log(f"Память: свободно {ram:.1f} ГБ оперативной, {total:.1f} ГБ всего; BlueStacks {player:.1f} ГБ, бот {own:.1f} ГБ")
        hours = self.cfg["launch"]["restart_every_hours"]
        reason = None
        if own > m["max_bot_gb"]:
            if self.background:
                raise BackgroundError(f"Бот занял {own:.1f} ГБ памяти. Перезапусти пульт.")
            log(f"Бот занял {own:.1f} ГБ памяти — перезапускаю его. Больше всего заняли: {top_processes()}")
            self.restart_self = True
            self.running = False
        elif total < m["critical_free_gb"] or ram < 0.5:
            reason = f"Памяти почти нет: {total:.1f} ГБ"
        elif not self.background and not self.in_combat and not self.waiting_login and total < m["min_free_gb"]:
            reason = f"Памяти мало: {total:.1f} ГБ"
        elif not self.in_combat and not self.waiting_login and hours and now - self.bluestacks_since > hours * 3600:
            reason = f"BlueStacks работает уже {hours} ч"
        if reason:
            if self.background:
                raise LowMemory(reason)
            log(f"{reason}. Больше всего заняли: {top_processes()}")
            self.ctl.release_all()
            self.in_combat = False
            self.launcher.restart(reason, self._should_stop)
            self.bluestacks_since = self.unknown_since = time.monotonic()

    def _wait_retry(self, seconds, deadline):
        until = min(deadline, time.monotonic() + seconds)
        while self.running:
            now = time.monotonic()
            if now >= deadline:
                return False
            if now >= until:
                return True
            time.sleep(min(0.2, until - now))
        return False

    def _recover(self, error, deadline):
        self.ctl.release_all()
        self.tap_unknown_until = 0
        log(f"Автопауза. {error}")
        if isinstance(error, LowMemory):
            m = self.cfg["memory"]
            while self._wait_retry(5, deadline):
                ram, total = system_free()
                if ram >= 0.5 and total >= m["critical_free_gb"]:
                    break
            else:
                return False
        # После двух секунд без кадров ввод уже запрещён. До десяти
        # секунд от последнего кадра даём декодеру восстановиться самому.
        delay = 1
        while self.running and time.monotonic() < deadline:
            try:
                if isinstance(error, LinkLost) and not isinstance(error, StaleFrame):
                    self.win.close()
                    w = self.cfg["window"]
                    self.win = AndroidWindow(w["title"], w["render_child"])
                    self.ctl.win = self.menu.win = self.launcher.win = self.win
                    if not self._wait_retry(delay, deadline):
                        return False
                    self.win.start(self.launcher)
                self.win.snapshot()
                break
            except StaleFrame as exc:
                if time.monotonic() - self.win.latest[0] < 10:
                    error = exc
                    if not self._wait_retry(0.2, deadline):
                        return False
                else:
                    error = LinkLost(str(exc))
            except LinkLost as exc:
                error = exc
                delay = min(30, delay * 2)
                log(f"{exc} Повтор через {delay} с.")
        else:
            return False
        now = time.monotonic()
        self.last_detect = self.mem_checked = -float("inf")
        self.shown = (None, now)
        self.unknown_since = now
        log("Свежий кадр Brawl Stars получен. Автопауза снята.")
        return True

    def run(self, minutes=0):
        threading.Thread(target=self._watch_keys, daemon=True).start()
        ctypes.windll.kernel32.SetThreadExecutionState(AWAKE_RUN)
        try:
            self.deadline = deadline = time.monotonic() + minutes * 60 if minutes else float("inf")
            if self.background:
                try:
                    self.win.start(self.launcher)
                except LinkLost as exc:
                    if not self._recover(exc, deadline):
                        return
                log("Фоновый режим подключён. Можно пользоваться компьютером.")
            elif self.cfg["launch"]["auto"] and not self.dry:
                if not self.launcher.ensure_window(should_stop=self._should_stop):
                    if not self.running:
                        return
                    raise RuntimeError("Не получилось запустить BlueStacks")
            else:
                self.win.find()
            if not self.dry and not self.background:
                self.win.activate()
            hk = self.cfg["hotkeys"]
            mode = " в режиме проверки (ничего не нажимаю)" if self.dry else ""
            log(f"Бот запущен{mode}. Задача: {self.cfg['task']}, режим: {self.cfg['game_mode']}. "
                f"{hk['pause'].upper()} — пауза, F9 или F10 — выход (или запусти «СТОП.bat»)")
            while self.running and time.monotonic() < deadline:
                try:
                    self.tick()
                except (LinkLost, LowMemory) as exc:
                    if not self._recover(exc, deadline):
                        break
                except ConnectionLost:
                    self.ctl.release_all()
                    self.tap_unknown_until = 0
                    time.sleep(0.3)
        except BackgroundError as exc:
            log(f"Фоновый режим остановлен. {exc}")
            self.running = False
        except BotStopped:  # остановили посреди действия в меню
            pass
        except pydirectinput.FailSafeException:  # мышь увели в левый верхний угол экрана
            log("Мышь в углу экрана — останавливаюсь")
            self.running = False
        finally:
            self.running = False  # завершить опрос клавиш и после таймера в режиме Windows
            ctypes.windll.kernel32.SetThreadExecutionState(AWAKE_END)
            try:
                self.ctl.release_all()
                self._finish_review()
            finally:
                if self.background:
                    self.win.close()
            log(f"Бот остановлен. Матчей сыграно: {self.matches}")

    def _finish_review(self, frame=None):
        if self.pending_review is None:
            return
        folder, data = self.pending_review
        if frame is not None:
            try:
                data["place"] = review.placement(frame, data["mode"])
            except Exception as exc:
                log(f"Не прочитал место — {exc}")
        review.save(folder, data)
        self.pending_review = None

    def _fight_frame(self, frame, captured_at, now):
        if self.paused or self._should_stop():
            self.ctl.release_all()
            return
        self.combat.step(frame, captured_at)
        self._sample(frame, now)
        if self.background:
            self.win.wait_next(captured_at)
        else:
            time.sleep(0.01)

    def tick(self):
        if not self.running:
            return
        try:
            self.win.grab_check()
        except BackgroundError:
            raise
        except RuntimeError:  # BlueStacks закрылся
            self.ctl.release_all()
            log("Окно BlueStacks пропало")
            if not (self.cfg["launch"]["auto"] and self.launcher.ensure_window(should_stop=self._should_stop)):
                time.sleep(5)
                return
            self.bluestacks_since = self.unknown_since = time.monotonic()
        if not self.dry:
            self._check_disk(time.monotonic())
            if self.running:
                self._check_memory(time.monotonic())
            if not self.running:
                return
        if not self._can_act():
            self.ctl.release_all()
            time.sleep(0.2)
            return
        captured_at, frame = self.win.snapshot() if self.background else (None, self.win.grab())
        if frame is None:
            time.sleep(0.5)
            return
        if self.dry:
            self._report(frame)
            time.sleep(0.5)
            return

        now = time.monotonic()
        if self.in_combat and now - self.last_detect < DETECT_EVERY and not _dialog_panel(frame):
            return self._fight_frame(frame, captured_at, now)
        self.last_detect = now
        screen, pos = self._detect(frame)
        if screen:
            self.home_launches = 0
            if screen.name in ("lobby", "matchmaking", "play_again", "results_exit", "waiting_exit", "defeat_exit"):
                self.interrupted_match = False
        if screen and screen.action == "combat":
            if any(now - self.last_click[key] < RELOAD_GRACE for key in RECONNECT_DIALOGS if key in self.last_click):
                time.sleep(0.2)
                return
            self.combat_seen = now
            if not self.in_combat:
                self._finish_review()
                self.in_combat = True
                if self.interrupted_match:
                    self.interrupted_match = False
                    log(f"Матч #{self.matches}: вернулся после разрыва связи")
                else:
                    self.matches += 1
                    self.tasks.on_match_start()
                    log(f"Матч #{self.matches}: бой начался")
                self.combat.reset()
                self.last_shot = now  # первые секунды — отсчёт и надпись на весь экран: снимать незачем
        elif self.in_combat and (screen or now - self.combat_seen > self.cfg["combat"]["exit_grace"]):
            self.in_combat = False
            self.interrupted_match = bool(screen and screen.name in RECONNECT_DIALOGS)
            self.ctl.release_all()
            if not self.interrupted_match:
                data = review.finish(self.combat, now)
                if data:
                    self.pending_review = (self.tasks.account or self.root, data)
            self.combat.stop()
            self.shown = (None, now)
            log("Соединение с боем потеряно" if self.interrupted_match else "Бой закончился")

        if self.in_combat:
            self.unknown_since = now
            return self._fight_frame(frame, captured_at, now)

        if self.learned.refresh():
            self.combat.apply_learned(self.learned.colors)
            log("Подхватил то, что выучил в окне обучения")
        name = screen.name if screen else "unknown"
        if name in ("play_again", "results_exit"):
            self._finish_review(frame)
        elif name == "lobby":
            self._finish_review()
        if screen:
            self.unknown_since = now
            self.waiting_login = False
        if name != self.shown[0]:
            self.shown = (name, now)
            if screen and screen.save_to:
                save_image(self._file(screen.save_to, "png"), frame)
        elif name == "lobby" and now < self.tasks.retry_at:
            # Ожидание повторной сверки профиля не считается зависанием.
            self.shown = (name, now)
        elif now - self.shown[1] > self.cfg["stuck_after"] and not self.waiting_login:  # окно входа не снимаем: там почта
            # Бот застрял: сохраняем кадр, чтобы потом сделать шаблон кнопки, которая уводит с этого экрана
            path = self._file(self.cfg["unknown_dir"], "png", prefix=f"{name}_")
            save_image(path, frame)
            self._prune(path.parent, self.cfg["unknown_keep"])
            log(f"Экран {name} держится больше {self.cfg['stuck_after']} с, сохранил {path.name}")
            self.shown = (name, now)
        if screen and screen.action == "hold" and now - self.last_click.get(name, 0) > screen.cooldown:
            log(f"{name}: удерживаю {screen.hold_time} с")
            self.ctl.hold_at(*(screen.click_at or pos), screen.hold_time)
            self.last_click[name] = now
            self.tap_unknown_until = time.monotonic() + screen.tap_unknown_after
        elif screen and screen.action == "swipe" and now - self.last_click.get(name, 0) > screen.cooldown:
            self._swipe_reward(screen, pos)
        elif screen and screen.action == "click" and now - self.last_click.get(name, 0) > screen.cooldown \
                and now - self.shown[1] >= screen.wait_first:
            if name in RECONNECT_DIALOGS:
                self._gate()
                fresh = self.win.grab()
                if fresh is None or not self.win.is_foreground():
                    return
                retry = self._reconnect_pos(screen, fresh)
                if not retry or not self.win.is_foreground():
                    return
                title, action = RECONNECT_DIALOGS[name]
                log(f"{title}, нажимаю «{action}»")
                self.tasks.mode_fails = 0
                self.tap_unknown_until = 0
                self.ctl.click_now(*retry)
                now = time.monotonic()
            elif name == "play_again" and self.tasks.wants_lobby():
                log("Выхожу в лобби")
                self.ctl.click(*self.cfg["menu"]["exit_button"])
            else:
                state = self.tasks.prepare() if name == "lobby" else "play"
                if state == "stop":
                    log("Останавливаюсь")
                    self.running = False
                elif state == "play":
                    if name == "lobby":
                        fresh = self.win.grab()
                        current, pos = self._detect(fresh) if fresh is not None else (None, None)
                        if not current or current.name != "lobby":
                            log("После выбора бойца лобби не видно, жду возвращения")
                            self.last_click[name] = time.monotonic()
                            return
                        self.combat.locator.set_map(self.menu.map_name())
                    log(f"{name}: нажимаю")
                    self.ctl.click(*(screen.click_at or pos))
                    self.tap_unknown_until = now + screen.tap_unknown_after
            self.last_click[name] = now
            # меню (выбор бойца, режима) могло занять минуты — незнакомый экран после клика считаем заново
            self.unknown_since = time.monotonic()
        elif not screen and self._login_screen(frame, now):
            self.unknown_since = time.monotonic()  # пока человек входит, таймеры перезапуска не идут
        elif not screen and now < self.tap_unknown_until and now - self.last_click.get(name, 0) > 1.5:
            self.ctl.click(640, 400)  # приз из Старр Дропа: тап — дальше
            self.last_click[name] = now
        elif not screen:
            self._leave_unknown(frame, now)
        time.sleep(0.3)

    def _swipe_reward(self, screen, pos):
        x, y = screen.click_at or pos
        for i in range(3):
            self._gate()
            if not self.win.is_foreground():
                break
            fresh = self.win.grab()
            if fresh is None or self._detect(fresh)[0] is not screen:
                break
            log(f"{screen.name}: свайп {i + 1}")
            self.ctl.drag(x, y + 110, x, y - 110, steps=12)
            self.last_click[screen.name] = time.monotonic()
            self.tap_unknown_until = self.last_click[screen.name] + screen.tap_unknown_after
            time.sleep(0.25)

    def _close_popup(self, x, y):
        """Окна поверх любого экрана: приглашение в команду — отклонить, cookies — принять все.
        Смотрим перед каждым кликом: лобби за затемнением тоже узнаётся, а клик попал бы в окно, например в «Принять».
        Там же кнопки из обучения. False — исходный клик делать не надо."""
        frame = self.win.grab()
        if frame is None:
            return False
        if reconnect_button(frame):
            raise ConnectionLost
        lines = ocr.read(frame)
        popup, button = find_popup(lines, self.cfg["popups"])
        if popup:
            log(f"{popup['name']}: жму «{popup['button']}»")
            self.ctl.click_now(button.x, button.y)
            time.sleep(POPUP_CLOSING)
            return True
        if self.learned.forbidden(frame, x, y):
            log("Эту кнопку мне показали как запретную: не нажимаю")
            return False
        return not self._press_learned(frame, lines)

    def _press_learned(self, frame, lines):
        """Кнопка, которую показал человек. Покупки и окна входа в аккаунт бот не нажимает, даже если показали."""
        found = self.learned.to_press(frame)
        if not found:
            return False
        index, x, y = found
        u = self.cfg["unknown_screen"]
        text = ocr.normalize(" ".join(line.text for line in lines))
        if any(ocr.normalize(w) in text for w in u["login_words"]):
            return False
        x1, y1, x2, y2 = self.learned.buttons[index]["box"]
        label = " ".join(line.text for line in lines if x1 - BUTTON_MARGIN <= line.x <= x2 + BUTTON_MARGIN
                         and y1 - BUTTON_MARGIN <= line.y <= y2 + BUTTON_MARGIN)
        if unsafe_text(label, u["never_words"]):
            log(f"Показанная кнопка «{label}» похожа на покупку: не нажимаю")
            return False
        log(f"Кнопка из обучения «{label}»: нажимаю")
        self.ctl.click_now(x, y)
        self.learned.pressed(index)
        time.sleep(POPUP_CLOSING)
        return True

    def _login_screen(self, frame, now):
        """Окно входа в аккаунт (Supercell ID, Google Play Игры): войти может только человек.
        Бот тут ничего не нажимает и ждёт, пока окно не закроется. Проверка раз в секунду: это чтение текста."""
        if now - self.login_checked >= 1.0:
            self.login_checked = now
            text = ocr.normalize(" ".join(line.text for line in ocr.read(frame)))
            words = [ocr.normalize(w) for w in self.cfg["unknown_screen"]["login_words"]]
            waiting = any(w in text for w in words)
            if waiting and not self.waiting_login:
                log("Окно входа в аккаунт: ничего не нажимаю, жду, пока войдёшь. F10 — остановить бота")
            elif self.waiting_login and not waiting:
                log("Окно входа закрылось, продолжаю")
            self.waiting_login = waiting
        return self.waiting_login

    def _leave_unknown(self, frame, now):
        """Незнакомый экран вне боя держится долго — выбраться с него (см. unknown_screen в config.yaml):
        безопасная кнопка по тексту («Забрать», «Продолжить»…) или крестик окна, иначе тап вверху, иначе «домой»."""
        u = self.cfg["unknown_screen"]
        shown_for = now - self.unknown_since
        launch = self.cfg["launch"]
        if shown_for < u["tap_after"] or now - self.last_click.get("unknown", 0) < 2.5 or self.launcher.booting():
            return
        self.last_click["unknown"] = now
        if launch["auto"] and self.launcher.on_home_screen(frame):
            self._on_bluestacks_home(now)  # тут только реклама: ничего не тапаем, открываем игру
            return
        loading = self.loading.seen(frame)
        if not loading:
            self._show_for_teaching(frame)
        if launch["auto"] and shown_for > launch["restart_after"]:
            self.launcher.restart("Игра зависла", self._should_stop)  # ничего не помогло
            self.bluestacks_since = self.unknown_since = self.relaunched = time.monotonic()
            return
        if launch["auto"] and shown_for > launch["relaunch_after"] and self.relaunched < self.unknown_since:
            self.launcher.launch_game()  # игра могла закрыться
            self.relaunched = now
            return
        if loading:  # таймеры выше всё равно спасут, если загрузка зависла
            return
        if self.learned.should_wait(frame):  # таймеры выше всё равно спасут, если экран завис
            if now - self.last_click.get("unknown_wait", 0) > 30:
                self.last_click["unknown_wait"] = now
                log("Незнакомый экран: мне показали здесь ждать, ничего не нажимаю")
            return
        button = self._safe_button(frame)
        if button:
            log(f"Незнакомый экран, жму «{button.text}»")
            self.ctl.click(button.x, button.y)
        elif self.close_x.find(frame):
            log("Незнакомое окно, закрываю крестиком")
            self.ctl.click(*self.close_x.find(frame))
        elif shown_for > u["home_after"] and now - self.last_click.get("unknown_home", 0) > 15:
            # «домой» в углу работает не везде (на экранах событий он не реагирует), а «назад» Android — почти всегда
            back = self.last_click.get("unknown_back", 0) < self.last_click.get("unknown_home_click", 0)
            if back:
                log("Незнакомый экран не уходит, жму «назад» (Esc)")
                self.ctl.press("esc")
                self.last_click["unknown_back"] = now
            else:
                log("Незнакомый экран не уходит, жму «домой»")
                self.ctl.click(*u["home_at"])
                self.last_click["unknown_home_click"] = now
            self.last_click["unknown_home"] = now
        else:
            log("Незнакомый экран, тапаю, чтобы пролистать")
            self.ctl.click(*u["tap_at"])

    def _show_for_teaching(self, frame):
        """Незнакомый экран — снимок в окно обучения, пока бот не начал нажимать наугад: человек покажет, что тут делать.
        Те же экраны второй раз не кладём, экраны с почтой не сохраняем."""
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 45), interpolation=cv2.INTER_AREA).astype(np.int16)
        if any(np.abs(small - p).mean() < SAME_SCREEN for p in self.unknown_prints):
            return
        self.unknown_prints.append(small)
        folder = self.root / "teach" / "frames"
        if sum(1 for _ in folder.glob("menu_unknown_*.jpg")) >= UNKNOWN_SHOWN:
            return
        if "@" in " ".join(line.text for line in ocr.read(frame)):
            return
        save_image(folder / f"menu_unknown_{datetime.now():%Y%m%d_%H%M%S}.jpg", frame)
        log("Незнакомый экран: снимок сохранён")

    def _on_bluestacks_home(self, now):
        """На экране главный экран BlueStacks: игра закрылась или её нет. Открываем; не открылась 2 раза — ставим
        из Play Store; не вышло — останавливаемся."""
        if now - self.relaunched < 45:
            return
        if self.home_launches >= 2:
            if self.cfg["launch"]["auto_install"] and self.launcher.install_game(self._should_stop):
                self.home_launches = 0
                self.unknown_since = self.relaunched = time.monotonic()
            elif self.running:
                log("Brawl Stars не открывается. Установи игру в BlueStacks сам, потом запусти бота снова. Останавливаюсь")
                self.running = False
            return
        self.home_launches += 1
        self.relaunched = now
        self.launcher.launch_game()

    def _safe_button(self, frame):
        """Кнопка, которую можно нажать без риска: забрать награду, продолжить, закрыть.
        Ничего, где есть цена или слова про покупку и улучшение."""
        words = [ocr.normalize(w) for w in self.cfg["unknown_screen"]["safe_words"]]
        bad = [ocr.normalize(w) for w in self.cfg["unknown_screen"]["never_words"]]
        for line in ocr.read(frame):
            text = ocr.normalize(line.text)
            if any(w in text for w in bad) or any(ch.isdigit() for ch in text):
                continue
            if any(w in text for w in words) or text in ("ОК", "OK"):
                return line
        return None

    def _can_act(self):
        if self.paused:
            return False
        focused = self.dry or self.win.is_foreground()
        if not focused and self.waiting_login:
            return False  # человек ушёл за кодом с почты: фокус не забираем и по чужому окну ничего не читаем
        teaching = not focused and TEACH_TITLE in self.win.foreground_title()
        if teaching != self.teaching:
            self.teaching = teaching
            log("Открыто окно обучения: жду и фокус не забираю" if teaching else "Окно обучения больше не на виду, продолжаю")
        if teaching:
            return False
        if focused == self.waiting_focus:  # фокус появился или пропал
            self.waiting_focus = not focused
            log("BlueStacks не в фокусе, возвращаю (F8 — пауза, чтобы пользоваться компьютером)"
                if self.waiting_focus else "BlueStacks в фокусе, продолжаю")
        if not focused and self.cfg["refocus"] and time.monotonic() - self.focus_tried > 5:
            self.focus_tried = time.monotonic()
            self.win.activate()
        return focused

    @staticmethod
    def _reconnect_pos(screen, frame):
        return screen.template.find(frame) or reconnect_button(frame, screen.name)

    def _detect(self, frame):
        # В бою почти все шаблоны проверяются до конца. OpenCV отпускает GIL.
        # В рабочих потоках только сравнение изображений. Диалоги с OCR
        # и короткие поиски в меню остаются в основном потоке.
        if SCREEN_POOL and getattr(self, "in_combat", False) and not _dialog_panel(frame):
            positions = list(SCREEN_POOL.map(lambda s: s.template.find(frame), self.screens))
            return next(((s, pos) for s, pos in zip(self.screens, positions) if pos), (None, None))
        for s in self.screens:
            pos = self._reconnect_pos(s, frame) if s.name in RECONNECT_DIALOGS else s.template.find(frame)
            if pos:
                return s, pos
        return None, None

    def _report(self, frame):
        """Режим --dry: показать совпадение с каждым шаблоном."""
        found = [s.name for s in self.screens if s.template.find(frame, exact=True)
                 or (s.name in RECONNECT_DIALOGS and reconnect_button(frame, s.name))]
        scores = "  ".join(f"{s.name}={s.template.score:.2f}" for s in self.screens)
        log(f"{found[0] if found else '???':<16} | {scores}")

    def _sample(self, frame, now):
        """Сохранять кадры боя для обучения YOLO (этап 2) и для окна обучения."""
        ds = self.cfg["dataset"]
        if ds["enabled"] and now - self.last_sample >= ds["interval"]:
            save_image(self._file(ds["dir"], "jpg"), frame)
            self.last_sample = now
        self._show_fight(frame, now)

    def _show_fight(self, frame, now):
        """Кадр боя — в окно обучения, даже если оно закрыто: карты меняются, а человек должен видеть текущую.
        Размеченные снимки не трогаем; из неразмеченных снятых в бою самые старые уступают место новым."""
        if now - self.last_shot < FIGHT_SHOT_EVERY or self.combat.sight.respawn_text.find(frame):
            return
        self.last_shot = now
        folder = self.root / "teach" / "frames"
        save_image(folder / f"combat_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg", frame)
        labels = self.root / "teach" / "labels"
        shots = sorted(f for f in folder.glob("combat_2*.jpg") if not (labels / f"{f.stem}.json").exists())  # имя — это время
        for old in shots[:-FIGHT_SHOTS]:
            old.unlink(missing_ok=True)

    @staticmethod
    def _prune(folder, keep):
        """Оставить в папке только самые новые снимки."""
        files = sorted(folder.glob("*.png"), key=lambda f: f.stat().st_mtime)
        for old in files[:-keep]:
            old.unlink(missing_ok=True)

    def _file(self, folder, ext, prefix=""):
        return self.root / folder / f"{prefix}{datetime.now():%Y%m%d_%H%M%S_%f}.{ext}"
