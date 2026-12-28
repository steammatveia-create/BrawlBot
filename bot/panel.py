"""Локальный графический пульт. Адрес и ключ действуют только до закрытия пульта."""
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import ocr, review
from .account import current_dir
from .bot import Bot
from .config import ROOT, load_config
from .log import log
from .roster import catalog


def options(data):
    cfg = load_config()
    task, mode = data["task"], data["mode"]
    if task not in ("trophies", "quests", "push") or mode not in ("trio", "solo", "duo"):
        raise ValueError("Выбери задачу и режим")
    minutes = int(data["minutes"])
    if not 0 <= minutes <= 1440:
        raise ValueError("Введи время от 0 до 1440 минут")
    cfg.update(task=task, game_mode=mode)
    if task == "push":
        name, target = data["hero"], int(data["target"])
        if name not in catalog(cfg).values() or not 1 <= target <= 999999999:
            raise ValueError("Проверь бойца и цель")
        cfg["push"].update(brawlers=[name], target=target, then="stop")
    return cfg, minutes


class Panel:
    def __init__(self):
        self.bot = None
        self.worker = None
        self.error = ""
        self.closed = False
        self.history_key = self.history = None
        self.token = secrets.token_urlsafe(24)
        self.page = Path(__file__).with_name("panel.html").read_text(encoding="utf-8").replace("__TOKEN__", self.token)

    @property
    def active(self):
        return bool(self.worker and self.worker.is_alive())

    def _history(self, hero):
        folder = current_dir(ROOT)
        try:
            info = (folder / "combat_history.jsonl").stat()
        except OSError:
            self.history_key = None
            return review.summary(folder, hero)
        key = folder, hero, info.st_mtime_ns, info.st_size
        if key != self.history_key:
            self.history = review.summary(folder, hero)
            self.history_key = key
        return self.history

    def _run(self, minutes):
        try:
            self.bot.run(minutes)
        except Exception as exc:
            self.error = str(exc)
            log(f"Ошибка запуска — {exc}")
        finally:
            self.bot.running = False

    def command(self, data):
        op = data["action"]
        if op == "start" and not self.active:
            cfg, minutes = options(data)
            self.error = ""
            self.bot = Bot(cfg, ROOT)
            self.worker = threading.Thread(target=self._run, args=(minutes,))
            self.worker.start()
        elif op == "stop" and self.active:
            self.bot.stop()
        elif op == "pause" and self.active:
            self.bot.toggle_pause()
        elif op == "exit" and not self.active:
            self.closed = True
        elif op == "init":
            cfg = load_config()
            return dict(heroes=sorted(catalog(cfg).values()), background=bool(cfg.get("background")),
                        mode=cfg["game_mode"])
        elif op != "state":
            raise ValueError("Сначала дождись завершения текущего действия")
        active = self.active
        combat = self.bot.combat if active else None
        return dict(active=active, paused=active and self.bot.paused, error=self.error,
                    name=combat.brawler if combat else "", actions=dict(combat.counts) if combat else {},
                    history=self._history(data.get("filter")))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, code=200, html=False):
        data = (body if html else json.dumps(body, ensure_ascii=False)).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def valid_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.valid_host() or self.path != "/":
            return self.reply({}, 404)
        self.reply(self.server.panel.page, html=True)

    def do_POST(self):
        panel = self.server.panel
        if (not self.valid_host() or self.path != "/command"
                or self.headers.get("Origin") != "http://" + self.headers["Host"]
                or self.headers.get("X-Panel") != panel.token):
            return self.reply({}, 403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 2048:
                raise ValueError("Проверь параметры")
            command = json.loads(self.rfile.read(n))
            self.reply(panel.command(command))
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
            self.reply({"error": str(exc)}, 400)


def main():
    from .teach import _open_window
    if ocr._jobs is None:
        ocr.use_worker()
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.timeout = .5
        server.panel = Panel()
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Открой пульт {url}  •  Вернуться в меню — Ctrl+C")
        _open_window(url)
        try:
            while not server.panel.closed:
                server.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            if server.panel.active:
                server.panel.bot.stop()
                server.panel.worker.join()
