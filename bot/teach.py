"""Приложение обучения: показывает снимки игры, человек отмечает, где что, а бот учится на этой разметке (teach_learn.py).
Это маленький сервер, видный только с этого компьютера, и страница teach_page.html в отдельном окне Edge.
Бой снимает сам бот, пока играет. Ещё снимки копятся, пока окно открыто и BlueStacks на переднем плане; F7 — снять кадр сейчас."""
import base64
import json
import os
import re
import subprocess
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import win32api

from . import ocr, teach_learn
from .bot import Screen
from .combat import CENTER, HUD_CIRCLES, SCALE, Combat
from .config import ROOT, load_config
from .learned import Learned, TEACH_TITLE, screen_print
from .loading import Loading
from .screen import GameWindow
from .vision import load_image, save_image

PORT = 8765
TEACH = ROOT / "teach"
FRAMES = TEACH / "frames"
LABELS = TEACH / "labels"
IMPORTED = TEACH / "imported.json"
PAGE = Path(__file__).with_name("teach_page.html")
EDGE = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]

CLASSES = [
    {"id": "wall", "name": "Стена", "code": "Digit1", "key": "1", "tool": "area", "group": "fight", "color": "#3b82f6",
     "hint": "Тяни — рамка. Кликай по углам — любая форма, замкни кликом по первому углу или Enter"},
    {"id": "solid", "name": "Препятствие", "code": "Digit2", "key": "2", "tool": "brush", "group": "fight", "color": "#f97316",
     "hint": "Вода, конусы, заборы: не пройти, но стрелять можно"},
    {"id": "bush", "name": "Куст", "code": "Digit3", "key": "3", "tool": "area", "group": "fight", "color": "#14b8a6",
     "hint": "Тяни — рамка. Кликай по углам — любая форма, замкни кликом по первому углу или Enter"},
    {"id": "gas", "name": "Газ", "code": "Digit4", "key": "4", "tool": "area", "group": "fight", "color": "#c084fc",
     "hint": "Тяни — рамка. Кликай по углам — любая форма, замкни кликом по первому углу или Enter"},
    {"id": "floor", "name": "Земля", "code": "Digit5", "key": "5", "tool": "brush", "group": "fight", "color": "#a8a29e",
     "hint": "Закрась там, где бот ошибочно видит стену, куст или газ"},
    {"id": "me", "name": "Я", "code": "Digit6", "key": "6", "tool": "box", "group": "fight", "color": "#22c55e",
     "hint": "Свой боец"},
    {"id": "mate", "name": "Союзник", "code": "Digit7", "key": "7", "tool": "box", "group": "fight", "color": "#38bdf8",
     "hint": "Боец твоей команды"},
    {"id": "enemy", "name": "Враг", "code": "Digit8", "key": "8", "tool": "box", "group": "fight", "color": "#ef4444",
     "hint": "Чужой боец"},
    {"id": "projectile", "name": "Снаряд врага", "code": "KeyJ", "key": "J", "tool": "box", "group": "fight", "color": "#ff723f",
     "hint": "Обведи яркое ядро летящего снаряда без следа. Нужны три разных кадра"},
    {"id": "crate", "name": "Ящик", "code": "Digit9", "key": "9", "tool": "box", "group": "fight", "color": "#eab308",
     "hint": "Ящик с кубом силы"},
    {"id": "cube", "name": "Куб силы", "code": "Digit0", "key": "0", "tool": "box", "group": "fight", "color": "#84cc16",
     "hint": "Куб, который лежит на земле"},
    {"id": "helper_enemy", "name": "Помощник врага", "code": "KeyR", "key": "R", "tool": "box", "group": "fight", "color": "#f472b6",
     "hint": "Турель, питомец или подопечный вражеского бойца, например у Мистера Пи"},
    {"id": "helper_mate", "name": "Помощник союзн.", "code": "KeyT", "key": "T", "tool": "box", "group": "fight", "color": "#a5f3fc",
     "hint": "Турель, питомец или подопечный твоего бойца или союзника"},
    {"id": "mate_arrow", "name": "Значок союзника", "code": "KeyG", "key": "G", "tool": "box", "group": "fight", "color": "#fde047",
     "hint": "Значок у края экрана: показывает, в какой стороне союзник за экраном"},
    {"id": "hp_me", "name": "Моё ХП", "code": "KeyY", "key": "Y", "tool": "box", "group": "hp", "color": "#4ade80",
     "hint": "Обведи полоску здоровья своего бойца"},
    {"id": "hp_mate", "name": "ХП союзника", "code": "KeyU", "key": "U", "tool": "box", "group": "hp", "color": "#7dd3fc",
     "hint": "Обведи полоску здоровья союзника"},
    {"id": "hp_enemy", "name": "ХП врага", "code": "KeyI", "key": "I", "tool": "box", "group": "hp", "color": "#fca5a5",
     "hint": "Обведи полоску здоровья врага"},
    {"id": "hp_helper_mate", "name": "ХП помощ. союзн.", "code": "KeyO", "key": "O", "tool": "box", "group": "hp", "color": "#bae6fd",
     "hint": "Обведи полоску здоровья турели или подопечного союзника"},
    {"id": "hp_helper_enemy", "name": "ХП помощ. врага", "code": "KeyP", "key": "P", "tool": "box", "group": "hp", "color": "#fbcfe8",
     "hint": "Обведи полоску здоровья турели или подопечного врага"},
    # метки, поставленные до разделения помощников: кнопки нет, но они должны показываться, чтобы их можно было исправить
    {"id": "helper", "name": "Чей помощник?", "tool": "box", "group": "old", "color": "#9ca3af",
     "hint": "Метка без стороны: убери её правой кнопкой и поставь заново"},
    {"id": "erase", "name": "Ластик", "code": "KeyE", "key": "E", "tool": "brush", "group": "fix", "color": "#ffffff",
     "hint": "Стирает выделенное под кистью: и твоё, и бота. Вернуть — Z"},
    {"id": "press", "name": "Нажимать", "code": "KeyQ", "key": "Q", "tool": "box", "group": "menu", "color": "#10b981",
     "hint": "Обведи кнопку: бот будет нажимать её на таком экране"},
    {"id": "never", "name": "Не нажимать", "code": "KeyW", "key": "W", "tool": "box", "group": "menu", "color": "#dc2626",
     "hint": "Обведи кнопку: бот не будет её нажимать"},
]
COLORS = {c["id"]: c["color"] for c in CLASSES}
LAYERS = {"wall": "Стены", "solid": "Препятствия", "bush": "Кусты", "gas": "Газ"}  # что бот закрашивает на снимке
CHANGED_SHARE = 0.005   # выученное заметно на снимке, если поменялась хотя бы такая доля экрана
SUGGEST_SIZE = {"me": (80, 110), "mate": (80, 110), "enemy": (80, 110), "crate": (90, 90), "cube": (50, 50)}

FIGHT_SCORE = 0.5       # бой или нет: порог ниже, чем в бою у бота, вспышки поверх счётчика не должны запутать (меню — до 0.36)
CAPTURE_CHECK = 3.0     # раз во столько секунд смотреть на BlueStacks
CAPTURE_FIGHT = 10.0    # кадры боя сохранять не чаще этого
SAME_SCREEN = 6.0       # средняя разница маленьких снимков меньше этого — тот же экран
MAX_FRAMES = 3000       # больше снимков сами не копим: это примерно 600 МБ
IMPORT_FIGHT = 200      # столько старых кадров боя взять из dataset/raw при первом запуске
IDLE_EXIT = 180.0       # окно закрыли (страница не отзывается столько секунд) — выключиться
LOCATE_SECONDS = 4.0    # дольше камеру на снимке не искать


def _bgr(color):
    return int(color[5:7], 16), int(color[3:5], 16), int(color[1:3], 16)


def _taken(path):
    """Когда снят кадр: время в имени файла. Старые снимки скопированы сюда позже, и время самого файла у них другое."""
    found = re.search(r"\d{8}_\d{6}", path.stem)
    try:
        return time.mktime(time.strptime(found.group(), "%Y%m%d_%H%M%S"))
    except (AttributeError, ValueError):
        return path.stat().st_mtime


class Teach:
    def __init__(self):
        for folder in (FRAMES, LABELS):
            folder.mkdir(parents=True, exist_ok=True)
        ocr.use_worker()  # текст читают поток снимков и потоки запросов, а они завершаются
        self.cfg = load_config()
        self.lock = threading.Lock()  # зрение бота и разбор кадров — по одному
        self.combat = Combat(self.cfg["combat"], None, ROOT, self.cfg["classes"], self.cfg["brawlers"])
        self.combat.locator.mode = self.cfg["game_mode"]
        self.fixes = {}  # снимок -> где на нём камера и какая это карта
        self.plain =Combat(self.cfg["combat"], None, ROOT, self.cfg["classes"], self.cfg["brawlers"])  # бот без выученного
        self.changed = None  # снимки, где видно выученное; считаются, когда их попросят
        self.learned = Learned(ROOT)
        self.combat.apply_learned(self.learned.colors)
        self.screens = [Screen(s, ROOT) for s in self.cfg["screens"]]
        self.fight_screens = [s for s in self.screens if s.action == "combat"]
        self.login = [ocr.normalize(w) for w in self.cfg["unknown_screen"]["login_words"]]
        self.loading = Loading(self.cfg["unknown_screen"]["loading"], ROOT)
        self.capture_state = "Смотрю на BlueStacks"
        self.importing = 0     # сколько старых снимков ещё разбирать
        self.prints = deque(maxlen=50)  # недавние снимки: те же экраны второй раз не сохраняем
        self.last_fight = 0.0
        self.seen_at = time.monotonic()

    # ---------- снимки ----------

    def _kind(self, frame):
        """combat — бой; known — экран, который бот и так знает, или загрузка (снимать незачем); menu — незнакомый экран или окно."""
        with self.lock:
            for s in self.fight_screens:
                s.template.find(frame)
                if s.template.score >= FIGHT_SCORE:
                    return "known" if self.combat.sight.respawn_text.find(frame) else "combat"  # ожидание возвращения — не бой
            if teach_learn._known_screen(frame, self.screens)[0]:
                return "known"
        return "known" if self.loading.seen(frame) else "menu"

    def _hide_useless(self):
        """Снимки загрузок и ожидания возвращения, накопленные раньше, убрать из показа: сами файлы и разметка остаются.
        Разметка на снимке с возвращением идёт в учёбу: стены и кусты на нём настоящие. Разметка на загрузках не идёт."""
        checked_file = TEACH / "checked.json"
        checked = set(json.loads(checked_file.read_text(encoding="utf-8"))) if checked_file.exists() else set()
        for f in sorted(FRAMES.glob("*.jpg")):
            if f.name in checked:
                continue
            checked.add(f.name)
            frame = load_image(f)
            if f.name.startswith("combat_"):
                with self.lock:
                    hide = {"respawn": True} if self.combat.sight.respawn_text.find(frame) else None
            else:
                hide = {"bad": True, "loading": True} if self.loading.seen(frame) else None
            if hide:
                labels = self.read_labels(f.stem)
                labels.update(hide)
                self.write_labels(f.stem, labels)
        checked_file.write_text(json.dumps(sorted(checked)), encoding="utf-8")

    def _has_login(self, frame):
        """Окна входа в аккаунт не сохраняем: там почта. Текст не прочитать — считаем, что вход: лучше не сохранить."""
        try:
            text = ocr.normalize(" ".join(line.text for line in ocr.read(frame)))
        except RuntimeError:
            return True
        return any(w in text for w in self.login)

    def _save(self, frame, kind):
        name = f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg"
        save_image(FRAMES / name, frame)
        return name

    @staticmethod
    def _print(frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 45), interpolation=cv2.INTER_AREA).astype(np.int16)

    def _capture_loop(self):
        win = GameWindow(self.cfg["window"]["title"], self.cfg["window"]["render_child"])
        checked, f9 = 0.0, False
        while True:
            time.sleep(0.1)
            down = bool(win32api.GetAsyncKeyState(0x76) & 0x8000)  # F7: F9 останавливает бота
            forced, f9 = down and not f9, down
            now = time.monotonic()
            if not forced and now - checked < CAPTURE_CHECK:
                continue
            checked = now
            try:
                self._capture_once(win, forced, now)
            except Exception as e:
                self.capture_state = f"Не получается снять кадр: {e}"

    def _capture_once(self, win, forced, now):
        try:
            win.grab_check()
        except RuntimeError:
            self.capture_state = "BlueStacks не запущен, новые снимки не копятся"
            return
        if not win.is_foreground():  # иначе на снимок попадёт чужое окно
            self.capture_state = "Снимки копятся, когда BlueStacks на переднем плане"
            return
        frame = win.grab()
        if frame is None:
            return
        if not forced and sum(1 for _ in FRAMES.glob("*.jpg")) >= MAX_FRAMES:
            self.capture_state = f"Снимков уже {MAX_FRAMES}, новые не копятся: разметь или удали старые"
            return
        kind = self._kind(frame)
        small = self._print(frame)
        if not forced:
            if kind == "known" or (kind == "combat" and now - self.last_fight < CAPTURE_FIGHT):
                return
            if kind == "menu" and any(np.abs(small - p).mean() < SAME_SCREEN for p in self.prints):
                return
        if kind != "combat" and self._has_login(frame):
            self.capture_state = "На экране вход в аккаунт: такие кадры не сохраняю"
            return
        self.prints.append(small)
        self.last_fight = now if kind == "combat" else self.last_fight
        self._save(frame, "combat" if kind == "combat" else "menu")
        self.capture_state = "Снимок сохранён" if forced else "Снимки копятся"

    def _import_old(self):
        """Первый запуск: взять снимки, которые бот уже сохранил. Сами они остаются на месте."""
        done = set(json.loads(IMPORTED.read_text(encoding="utf-8"))) if IMPORTED.exists() else set()
        raw = sorted((ROOT / "dataset" / "raw").glob("*.jpg"))
        step = max(len(raw) // IMPORT_FIGHT, 1)
        files = raw[::step][:IMPORT_FIGHT] + sorted((ROOT / "unknown").glob("*.png"))
        files = [f for f in files if f.name not in done]
        self.importing = len(files)
        prints = []
        for f in files:
            self.importing -= 1
            done.add(f.name)
            try:
                frame = cv2.resize(load_image(f), (1280, 720), interpolation=cv2.INTER_AREA)
            except FileNotFoundError:
                continue
            small = self._print(frame)
            if any(np.abs(small - p).mean() < SAME_SCREEN for p in prints):
                continue
            kind = self._kind(frame)
            if kind == "known" or (kind == "menu" and self._has_login(frame)):
                continue
            prints.append(small)
            save_image(FRAMES / f"{kind}_old_{f.stem}.jpg", frame)
        IMPORTED.write_text(json.dumps(sorted(done)), encoding="utf-8")
        self._hide_useless()

    # ---------- разметка ----------

    @staticmethod
    def _path(folder, name, ext):
        """Только имена наших файлов: сервер не должен отдавать ничего другого."""
        if not re.fullmatch(r"[\w-]+", name):
            raise ValueError(name)
        return folder / f"{name}{ext}"

    def read_labels(self, name):
        path = self._path(LABELS, name, ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {"items": [], "done": False, "bad": False, "note": ""}

    def write_labels(self, name, labels):
        self._path(FRAMES, name, ".jpg").stat()  # такой снимок есть
        path = self._path(LABELS, name, ".json")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)

    def frame_list(self):
        states = {}
        for path in LABELS.glob("*.json"):
            try:
                labels = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            states[path.stem] = "bad" if labels.get("bad") or labels.get("respawn") else "done" if labels.get("done") else \
                "started" if labels.get("items") or labels.get("note") or labels.get("wait") else "new"
        files = sorted(((_taken(f), f) for f in FRAMES.glob("*.jpg")), key=lambda x: x[0], reverse=True)  # карта меняется: сначала свежие
        return [{"name": f.stem, "kind": "combat" if f.name.startswith("combat_") else "menu",
                 "state": states.get(f.stem, "new"), "time": time.strftime("%d.%m в %H:%M", time.localtime(taken))} for taken, f in files]

    def bot_view(self, name):
        """Что бот видит на снимке: заливка стен, кустов, газа и рамки вокруг найденного."""
        frame = load_image(self._path(FRAMES, name, ".jpg"))
        with self.lock:
            view = teach_learn.look(self.combat, frame)
            small = cv2.resize(frame, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            me = view.me or CENTER
            menu = name.startswith("menu_")  # вне боя стены и бойцы не нужны: только то, что бот сделает на экране
            layers = {} if menu else {cls: teach_learn.seen(self.combat, cls, hsv, me) for cls in LAYERS}
            before = {} if menu else {cls: teach_learn.seen(self.plain, cls, hsv, me) for cls in LAYERS}
            fix = self._locate(name, small, view.me) if view.me and not menu else None
            if fix:  # карта известна: бот верит раскладке, а не цвету, и показать надо именно её
                land = fix.land(hsv.shape[:2], SCALE)
                layers.update(wall=land.walls, solid=land.water | land.boxes, bush=land.bush)
                before = layers
            rules = self._rules(frame) if menu else {}
            visible = self.combat._hidden(hsv) == 0  # под кнопками и надписями цвета не видно: там новому не научишься
        overlay = np.zeros((*hsv.shape[:2], 4), np.uint8)
        changes = []
        for cls, mask in layers.items():
            overlay[mask] = (*_bgr(COLORS[cls]), 120)
            added, removed = mask & ~before[cls] & visible, before[cls] & ~mask & visible
            if added.any() or removed.any():
                changes.append({"name": LAYERS[cls], "added": round(float(added.mean()) * 100, 1), "removed": round(float(removed.mean()) * 100, 1)})
            overlay[added] = (*_bgr(COLORS[cls]), 210)  # новое: ярче и в белой обводке
            overlay[added & (cv2.erode(added.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)] = (255, 255, 255, 255)
            overlay[removed] = (0, 0, 255, 170)         # бот разучился считать это таким: красным
        png = cv2.imencode(".png", overlay)[1].tobytes()
        objects = []
        found = {} if menu else {"me": [view.me] if view.me else [], "mate": view.mates, "enemy": view.enemies,
                                 "crate": view.boxes, "cube": view.cubes}
        for cls, points in found.items():
            w, h = SUGGEST_SIZE[cls]
            for p in points:
                x, y = int(p[0]), int(p[1])
                objects.append({"cls": cls, "box": [max(x - w // 2, 0), max(y - h // 2, 0), min(x + w // 2, 1280), min(y + h // 2, 720)]})
        title = self.combat.locator.atlas.names.get(fix.layout, fix.layout) if fix else None
        return {"overlay": "data:image/png;base64," + base64.b64encode(png).decode(), "objects": objects, "hud": HUD_CIRCLES,
                "changes": changes, "rules": rules, "map": title}

    def _locate(self, name, small, me):
        """Где на снимке камера. None — не нашли: тогда показываем то, что бот видит по цвету. Снимки идут не подряд,
        поэтому для каждого свой короткий поиск, и начинается он с карты прошлого снимка."""
        if name not in self.fixes:
            locator = self.combat.locator
            locator.reset()
            fix, now, end = None, 1000.0, time.monotonic() + LOCATE_SECONDS
            while fix is None and time.monotonic() < end:
                fix = locator.update(small, now, me)
                now += 0.25
            self.fixes[name] = fix
        return self.fixes[name]

    def _rules(self, frame):
        """Что бот выучил про этот незнакомый экран: какие показанные кнопки на нём узнал и надо ли на нём ждать."""
        gray = screen_print(frame)
        rules = {"press": [], "never": [], "wait": self.learned.should_wait(frame)}
        for button in self.learned.buttons:
            if self.learned._find(button, frame, gray):
                rules["press" if button["press"] else "never"].append(button["box"])
        return rules

    def changed_frames(self):
        """Снимки, на которых видно выученное: новые цвета на боевых, кнопки и «ждать» на незнакомых экранах."""
        if self.changed is not None:
            return self.changed
        colors = self.learned.colors
        classes = [cls for cls in LAYERS if cls in colors or f"not_{cls}" in colors]
        found = []
        for f in self.frame_list():
            if f["state"] == "bad":
                continue
            frame = load_image(self._path(FRAMES, f["name"], ".jpg"))
            with self.lock:
                if f["kind"] == "menu":
                    rules = self._rules(frame)
                    if rules["wait"] or rules["press"] or rules["never"]:
                        found.append(f["name"])
                elif classes:
                    small = cv2.resize(frame, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
                    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                    visible = self.combat._hidden(hsv) == 0
                    if any(((teach_learn.seen(self.combat, cls, hsv, CENTER) != teach_learn.seen(self.plain, cls, hsv, CENTER)) & visible).mean() >= CHANGED_SHARE
                           for cls in classes):
                        found.append(f["name"])
        self.changed = found
        return found

    def status(self):
        items = {}
        frames = self.frame_list()
        for path in LABELS.glob("*.json"):
            try:
                for item in json.loads(path.read_text(encoding="utf-8")).get("items", []):
                    items[item["cls"]] = items.get(item["cls"], 0) + 1
            except ValueError:
                continue
        done = sum(f["state"] == "done" and f["kind"] == "combat" for f in frames)
        fights = sum(f["kind"] == "combat" and f["state"] != "bad" for f in frames)
        return {"capture": self.capture_state, "frames": len(frames), "done": done, "items": items, "fights": fights,
                "importing": self.importing, "learned": self.learned.path.exists(), "newest": frames[0]["name"] if frames else None}

    def run_learning(self):
        frames, labeled = [], set()
        for path in LABELS.glob("*.json"):
            labels = json.loads(path.read_text(encoding="utf-8"))
            image = FRAMES / f"{path.stem}.jpg"
            labeled.add(image.name)
            if labels.get("bad") or not (labels.get("items") or labels.get("wait")) or not image.exists():
                continue
            frames.append((image.name, load_image(image), labels))
        others = teach_learn.pick_others(sorted(FRAMES.glob("*.jpg")), labeled)
        with self.lock:
            lines = teach_learn.learn(ROOT, self.cfg, self.combat, self.screens, frames, others)
            self.learned.refresh()
            self.combat.apply_learned(self.learned.colors)
            self.changed = None
        return [{"ok": bool(ok), "text": text} for ok, text in lines]

    def forget(self):
        """Забыть выученное: файл остаётся рядом под другим именем, разметка не трогается."""
        path = self.learned.path
        if path.exists():
            path.replace(ROOT / "learned.old.yaml")
        with self.lock:
            self.learned.refresh()
            self.combat.apply_learned(self.learned.colors)
            self.changed = None


class Handler(BaseHTTPRequestHandler):
    teach = None

    def log_message(self, *args):
        pass

    def _send(self, body, kind="application/json; charset=utf-8", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

    def _own_host(self):
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def _trusted(self):
        """Запись — только со своей страницы: чужой сайт в браузере не должен менять разметку."""
        return self._own_host() and self.headers.get("X-Teach") == "1"

    def do_GET(self):
        teach = self.teach
        teach.seen_at = time.monotonic()
        if not self._own_host():
            return self._send({"error": "чужой адрес"}, status=403)
        path = self.path.split("?")[0]
        try:
            if path == "/":
                return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/classes":
                return self._send(CLASSES)
            if path == "/api/frames":
                return self._send(teach.frame_list())
            if path == "/api/status":
                return self._send(teach.status())
            if path == "/api/changed":
                return self._send(teach.changed_frames())
            if path.startswith("/img/"):
                return self._send(teach._path(FRAMES, path[5:], ".jpg").read_bytes(), "image/jpeg")
            if path.startswith("/api/frame/"):
                name = path[11:]
                return self._send({"labels": teach.read_labels(name), "bot": teach.bot_view(name)})
        except (ValueError, FileNotFoundError):
            return self._send({"error": "нет такого снимка"}, status=404)
        except Exception as e:
            return self._send({"error": str(e)}, status=500)
        self._send({"error": "нет такого адреса"}, status=404)

    def do_POST(self):
        teach = self.teach
        teach.seen_at = time.monotonic()
        if not self._trusted():
            return self._send({"error": "чужой адрес"}, status=403)
        path = self.path
        try:
            if path.startswith("/api/frame/"):
                teach.write_labels(path[11:], self._body())
                return self._send({"ok": True})
            if path == "/api/learn":
                return self._send(teach.run_learning())
            if path == "/api/forget":
                teach.forget()
                return self._send({"ok": True})
        except (ValueError, FileNotFoundError):
            return self._send({"error": "нет такого снимка"}, status=404)
        except Exception as e:
            return self._send({"error": str(e)}, status=500)
        self._send({"error": "нет такого адреса"}, status=404)


def _open_window(url):
    """Отдельное окно без вкладок и адресной строки; нет Edge — обычный браузер."""
    for edge in EDGE:
        if os.path.exists(edge):
            subprocess.Popen([edge, f"--app={url}", "--window-size=1500,900"])
            return
    webbrowser.open(url)


def main(window=True, port=None):
    global PORT
    PORT = port or PORT
    url = f"http://127.0.0.1:{PORT}/"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:  # уже открыто: показать то же окно ещё раз
        print("Обучение уже запущено, открываю окно")
        if window:
            _open_window(url)
        return
    teach = Teach()
    Handler.teach = teach
    threading.Thread(target=teach._capture_loop, daemon=True).start()
    threading.Thread(target=teach._import_old, daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"{TEACH_TITLE}: {url}")
    print("Это окно закроется само, когда закроешь окно обучения.")
    if window:
        _open_window(url)
    while time.monotonic() - teach.seen_at < IDLE_EXIT:
        time.sleep(5)
    os._exit(0)
