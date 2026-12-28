"""Фоновый режим BlueStacks. Видео и мультитач идут через локальный ADB и scrcpy 3.3.4."""
import hashlib
import re
import secrets
import socket
import struct
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path

import cv2

from .bluestacks import _data_dir
from .screen import GameWindow

VERSION = "3.3.4"
SERVER = Path(__file__).parent / "vendor" / "scrcpy" / f"scrcpy-server-v{VERSION}"
SERVER_SHA256 = "8588238c9a5a00aa542906b6ec7e6d5541d9ffb9b5d0f6e1bc0e365e2303079e"
GAME = b"com.supercell.brawlstars/"
ADB_HELP = "В BlueStacks открой Настройки → Дополнительно → Android Debug Bridge (ADB) и нажми «Сохранить»."


class BackgroundError(RuntimeError):
    """Безопасно остановить фоновый режим. Не переключаться на управление Windows."""


class LinkLost(BackgroundError):
    """Временный сбой ADB или scrcpy."""


class StaleFrame(LinkLost):
    """Декодер работает, но последний кадр устарел."""


def endpoint(instance):
    path = _data_dir() / "bluestacks.conf"
    text = path.read_text(encoding="utf-8", errors="replace")
    if 'bst.enable_adb_access="1"' not in text:
        raise BackgroundError(ADB_HELP)
    for field in ("status.adb_port", "adb_port"):
        key = re.escape(f"bst.instance.{instance}.{field}")
        match = re.search(rf'^{key}="([0-9]+)"', text, re.M)
        if match and 0 < int(match[1]) <= 65535:
            return f"127.0.0.1:{match[1]}"
    raise BackgroundError(f"Не найден локальный порт ADB для {instance}.")


def _read(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Соединение с BlueStacks закрыто")
        data.extend(chunk)
    return bytes(data)


def _stream(serial, service):
    # Через сервер ADB на этом ПК, без проброса новых TCP-портов.
    sock = socket.create_connection(("127.0.0.1", 5037), timeout=4)
    try:
        for msg in ("host:transport:" + serial, service):
            sock.sendall(f"{len(msg):04x}{msg}".encode("ascii"))
            if _read(sock, 4) != b"OKAY":
                raise ConnectionError("Сервис ADB ещё не готов")
        return sock
    except Exception:
        sock.close()
        raise


class AndroidWindow(GameWindow):
    """Подменяет только источник кадров. Не снимает рабочий стол даже при ошибке."""

    def __init__(self, title, child):
        super().__init__(title, child)
        self.video = self.control = self.process = self.reader = None
        self.latest = None
        self.error = None
        self.stopping = threading.Event()
        self.ready = threading.Event()
        self.focus_checked = -1e9
        self.remote = None

    def _adb(self, *args):
        return subprocess.run([self.adb, *args], capture_output=True, timeout=12, check=True,
                              creationflags=subprocess.CREATE_NO_WINDOW)

    def start(self, launcher):
        try:
            self.find()
            self.adb = launcher.player.with_name("HD-Adb.exe")
            self.serial = endpoint(launcher.instance)
            if hashlib.sha256(SERVER.read_bytes()).hexdigest() != SERVER_SHA256:
                raise BackgroundError("Повреждён файл scrcpy-server. Распакуй программу заново.")
            self._adb("connect", self.serial)
            self.check_game()
            scid = f"{secrets.randbits(31):08x}"
            remote = f"/data/local/tmp/brawlbot-{scid}.jar"
            self._adb("-s", self.serial, "push", str(SERVER), remote)
            self.remote = remote
            self.process = subprocess.Popen(
                [self.adb, "-s", self.serial, "shell", "CLASSPATH=" + remote, "app_process", "/",
                 "com.genymobile.scrcpy.Server", VERSION, "scid=" + scid, "tunnel_forward=true",
                 "audio=false", "power_on=false", "clipboard_autosync=false", "cleanup=false",
                 "send_device_meta=false", "max_size=1280", "max_fps=24", "video_bit_rate=8000000"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
            service = "localabstract:scrcpy_" + scid
            for _ in range(60):
                if self.process.poll() is not None:
                    break
                try:
                    self.video = _stream(self.serial, service)
                    break
                except OSError:
                    time.sleep(0.1)
            if not self.video or _read(self.video, 1) != b"\0":
                raise LinkLost("Не запустился канал scrcpy в BlueStacks.")
            self.control = _stream(self.serial, service)
            codec, self.width, self.height = struct.unpack(">4sII", _read(self.video, 12))
            if codec != b"h264" or not 1.74 < self.width / max(self.height, 1) < 1.81:
                raise BackgroundError("Для фонового режима выбери в BlueStacks горизонтальный экран 16:9.")
            self.video.settimeout(10)
            self.reader = threading.Thread(target=self._decode, daemon=True)
            self.reader.start()
            self.ready.wait(6)
            self.grab()
        except BackgroundError:
            raise
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            raise LinkLost(f"Запусти BlueStacks с Brawl Stars. {ADB_HELP} ({exc})") from exc

    def _decode(self):
        try:
            import av
            decoder = av.CodecContext.create("h264", "r")
            decoder.thread_count = 1
            header = b""
            while not self.stopping.is_set():
                flags, size = struct.unpack(">QI", _read(self.video, 12))
                if not 0 < size <= 8 * 1024 * 1024:
                    raise BackgroundError("Неверный размер видеокадра.")
                packet = _read(self.video, size)
                if flags & (1 << 63):
                    header = packet
                    continue
                for decoded in decoder.decode(av.Packet(header + packet)):
                    if (decoded.width, decoded.height) != (self.width, self.height):
                        raise BackgroundError("Размер экрана изменился. Перезапусти бота.")
                    frame = decoded.to_ndarray(format="bgr24")
                    if frame.shape[:2] != (720, 1280):
                        frame = cv2.resize(frame, (1280, 720))
                    self.latest = (time.monotonic(), frame)
                    self.ready.set()
                header = b""
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            self.ready.set()

    def check_game(self):
        now = time.monotonic()
        if now - self.focus_checked < 0.4:
            return
        try:
            with _stream(self.serial, "shell:dumpsys window windows | grep mCurrentFocus") as sock:
                focus = b"".join(iter(lambda: sock.recv(4096), b""))
        except OSError as exc:
            raise LinkLost(f"Потеряно подключение к BlueStacks. {ADB_HELP}") from exc
        if GAME not in focus:
            raise LinkLost("Открой Brawl Stars в BlueStacks. Ввод в другое приложение отключён.")
        self.focus_checked = now

    def grab_check(self):
        self.check_game()

    def grab(self):
        return self.snapshot()[1]

    def wait_next(self, captured_at):
        """Декодер будит цикл боя. Тайм-аут оставляет доступными паузу и проверку связи."""
        self.ready.clear()
        # Кадр мог прийти и до clear(), и между проверкой и wait().
        if not self.error and self.latest and self.latest[0] == captured_at:
            self.ready.wait(.04)

    def snapshot(self):
        self.check_game()
        snap = self.latest
        if self.error or not snap:
            raise LinkLost("Нет видеопотока BlueStacks. " + (self.error or ""))
        if time.monotonic() - snap[0] > 2:
            raise StaleFrame("Кадры BlueStacks не обновляются.")
        return snap

    def is_foreground(self):
        # Важен фокус Android. Окно Windows может быть перекрыто или свёрнуто.
        self.check_game()
        return True

    def activate(self):
        pass

    def send(self, packet, release=False):
        if not release:
            self.grab()  # запрещаем ввод вслепую
        try:
            self.control.sendall(packet)
        except OSError as exc:
            raise LinkLost("Канал управления BlueStacks закрыт.") from exc

    def close(self):
        self.stopping.set()
        for sock in (self.control, self.video):
            if sock is not None:
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                sock.close()
        if self.reader:
            self.reader.join(2)
        if self.process:
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
        if self.remote:
            with suppress(OSError, subprocess.SubprocessError):
                self._adb("-s", self.serial, "shell", "rm", "-f", self.remote)
            self.remote = None
