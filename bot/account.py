"""У каждого аккаунта свои данные: список бойцов, статистика, заказ, отметки о приглашениях и шаблон ника — в папке
accounts/<номер>. Основной идентификатор — тег профиля, без API остаётся сравнение картинки ника."""
import shutil
import time

import cv2

from . import ocr
from .log import log
from .vision import load_image, save_image

NICK = (45, 70, 135, 98)       # ник в лобби, под значком игрока
NICK_TEXT = (55, 72, 125, 98)  # он же для чтения: при такой рамке OCR ошибается меньше
SAME_NICK = 0.9       # тот же ник на разных снимках совпадает на 0.99, другой на той же плашке — на 0.35
NICK_MARGIN = 4       # сравниваем без краёв рамки: кадр мог сдвинуться на пиксель
NICK_TRIES = 3        # незнакомый ник: посмотреть ещё раз, вдруг его на миг закрыло окно
OLD_FILES = ("roster.json", "brawler_stats.json", "state.json", "order.json")  # раньше лежали в папке бота, один набор на всех


def current_dir(root):
    """Папка аккаунта, на котором бот был в последний раз. Пока бот ни разу не определил аккаунт — папка бота."""
    try:
        return root / "accounts" / (root / "accounts" / "current.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return root


def account_name(folder):
    """Как называть аккаунт в логе и отчёте."""
    try:
        return (folder / "name.txt").read_text(encoding="utf-8").strip() or f"аккаунт {folder.name}"
    except OSError:
        return f"аккаунт {folder.name}"


def account_tag(folder):
    try:
        return (folder / "tag.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


class Accounts:
    def __init__(self, root):
        self.root = root
        self.folder = root / "accounts"

    def open(self, grab, tag=None):
        """Папка аккаунта, который сейчас в лобби; незнакомый ник — новая папка. None — кадра нет."""
        frame, found = None, None
        for attempt in range(NICK_TRIES):
            frame = grab()
            found = self._known(frame, tag) if frame is not None else None
            if found:
                break
            if attempt < NICK_TRIES - 1:
                time.sleep(0.5)
        if frame is None:
            return None
        # start.bat запускается из исходников, а пульт лежит в подпапке BrawlBot.
        # Пустой профиль без истории может соответствовать уже известному профилю пульта.
        other = self.root / "BrawlBot"
        if (self.root / "run.py").is_file() and (other / "accounts").is_dir():
            shared = Accounts(other)
            existing = shared._known(frame, tag)
            if existing and (existing / "roster.json").is_file() and (
                    not found or not any((found / n).exists() for n in ("roster.json", "brawler_stats.json", "order.json"))):
                if tag:
                    (existing / "tag.txt").write_text(tag, encoding="utf-8")
                (shared.folder / "current.txt").write_text(existing.name, encoding="utf-8")
                return existing
        found = found or self._create(frame)
        if tag:
            (found / "tag.txt").write_text(tag, encoding="utf-8")
        self._take_old_files(found)
        (self.folder / "current.txt").write_text(found.name, encoding="utf-8")
        return found

    def _known(self, frame, tag=None):
        if not self.folder.exists():
            return None
        x1, y1, x2, y2 = NICK
        crop = frame[y1:y2, x1:x2]
        folders = sorted(p for p in self.folder.iterdir() if (p / "nick.png").exists())
        if tag:
            for folder in folders:
                if account_tag(folder) == tag:
                    return folder
        for folder in folders:
            if tag and account_tag(folder):
                continue
            nick = load_image(folder / "nick.png")[NICK_MARGIN:-NICK_MARGIN, NICK_MARGIN:-NICK_MARGIN]
            if cv2.matchTemplate(crop, nick, cv2.TM_CCOEFF_NORMED).max() >= SAME_NICK:
                return folder
        return None

    def _create(self, frame):
        self.folder.mkdir(exist_ok=True)
        numbers = [int(p.name) for p in self.folder.iterdir() if p.is_dir() and p.name.isdigit()]
        folder = self.folder / str(max(numbers, default=0) + 1)
        folder.mkdir()
        x1, y1, x2, y2 = NICK
        save_image(folder / "nick.png", frame[y1:y2, x1:x2])
        name = " ".join(line.text for line in ocr.read(frame, NICK_TEXT, scale=3)).strip()
        (folder / "name.txt").write_text(name, encoding="utf-8")
        log(f"Новый аккаунт: {name or folder.name}, его данные будут в папке accounts\\{folder.name}")
        return folder

    def _take_old_files(self, folder):
        """Данные, накопленные до разделения, — того аккаунта, чей номер записан в legacy_owner.txt."""
        marker = self.folder / "legacy_owner.txt"
        if not marker.exists() or marker.read_text(encoding="utf-8").strip() != folder.name:
            return
        for name in OLD_FILES:
            if (self.root / name).exists() and not (folder / name).exists():
                shutil.copy2(self.root / name, folder / name)
        template = self.root / "templates" / "own_name.png"
        if template.exists() and not (folder / "own_name.png").exists():
            shutil.copy2(template, folder / "own_name.png")
        marker.unlink()
        log(f"Прежние данные перенесены в папку accounts\\{folder.name}")
