"""Бойцы аккаунта: имя, класс, прайм (престиж), кубки. Сохраняется в roster.json и пополняется сам,
когда бот выбирает бойца и проверяет его кубки, — отдельно обходить всех бойцов не нужно."""
import json
import re
import shutil
from collections import Counter
from datetime import datetime

import cv2

from . import ocr

CARD_NAME = (90, 130, 360, 200)  # на странице бойца
CARD_TITLE = (107, 78, 450, 195)  # обе строки названия скина
CARD_INTRO = (17, 352, 350, 410)  # начало описания под полосой кубков
CARD_CLASS = (140, 195, 330, 228)
CARD_TROPHIES = (110, 282, 285, 320)
PRESTIGE_DIGIT = (36, 328, 86, 362)  # цифра прайма под значком (у прайма 0 её нет)
CLASSES = {  # слово на карточке -> класс для тактики
    "ТАНК": "tank", "УБИЙ": "assassin", "СНАЙП": "marksman", "МЕТАТ": "artillery", "АРТИЛ": "artillery",
    "КОНТРОЛ": "controller", "ПОДДЕРЖ": "support", "УРОН": "damage", "СТРЕЛ": "marksman",
}


def total(b):
    """Кубки с учётом прайма: прайм 1 и 500 на карточке — это 1500."""
    return b["prestige"] * 1000 + b["trophies"]


def plan_steps(cfg):
    """Общие ступени для пульта и игры, в том числе нестандартный потолок."""
    limit = cfg["trophies"]["ceiling"]
    return sorted({step for step in cfg["trophies"]["plan"] if 0 < step < limit} | {limit})


def catalog(cfg):
    return {ocr.normalize(n): " ".join(n.split())
            for n in (*cfg["combat"].get("ranges", {}), *cfg.get("brawlers", {}))}


def clean_name(text):
    """Убрать мусор OCR вокруг имени: значки, одиночные буквы от иконок рядом («Ч КОЛЕТТ» -> «КОЛЕТТ»)."""
    text = re.sub(r"[^0-9A-Za-zА-Яа-яЁё .\-]", " ", text).upper()
    words = text.split()
    while len(words) > 1 and len(words[0]) == 1:
        words.pop(0)
    return " ".join(words)


def class_of(text):
    norm = ocr.normalize(text)
    for word, cls in CLASSES.items():
        if ocr.normalize(word) in norm:
            return cls
    if norm.endswith("НК") and len(norm) <= 5:  # «ТАНК» на оранжевой плашке OCR читает как «ТДНК», «ОНК»
        return "tank"
    return "unknown"


def prestige_digit(frame):
    """Прайм по цифре под значком: 0 — цифры нет. Цифры 1/2/3 различаем по форме белого пятна."""
    x1, y1, x2, y2 = PRESTIGE_DIGIT
    white = cv2.inRange(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV), (0, 0, 200), (180, 70, 255))
    n, _, stats, _ = cv2.connectedComponentsWithStats(white)
    blobs = [s for s in stats[1:] if s[3] >= 10 and s[4] >= 15]  # повыше пары пикселей
    if not blobs:
        return 0
    x, y, w, h, _ = max(blobs, key=lambda s: s[4])
    if w / h < 0.55:  # единица бывает и 8×16, и 8×17 на соседних кадрах
        return 1
    digit = white[y:y + h, x:x + w] > 0
    bottom = digit[int(h * 0.8):].mean()
    return 2 if bottom > 0.55 else 3


def card_trophies(frame):
    """Подтвердить дробь хотя бы на двух масштабах. Блик слева иногда добавляет цифру."""
    votes = Counter()
    # Если OCR склеил дробь в слово («злооо»), убираем полутени и блики
    # и читаем на других масштабах. Один и тот же масштаб не голосует дважды.
    for scale, threshold in ((2, 190), (3, 190), (1.5, 190), (2.5, 230), (3.5, 230), (1, 230)):
        readings = set()
        for line in ocr.read_white(frame, CARD_TROPHIES, scale=scale, min_value=threshold):
            for value, maximum in re.findall(r"(?<!\d)(\d{1,4})\s*/\s*(\d{1,4})(?!\d)", line.text):
                if 0 <= int(value) <= int(maximum) <= 1000 and int(maximum) > 0:
                    readings.add((int(value), int(maximum)))
        if len(readings) == 1:
            pair = readings.pop()
            votes[pair] += 1
            if votes[pair] >= 2:
                return pair[0]
    return None


def read_card(frame, verified_points=None):
    """Страница бойца -> dict или None, если это не страница бойца."""
    if frame is None:
        return None
    name = " ".join(l.text for l in ocr.read_white(frame, CARD_NAME, scale=2)).strip().upper()
    if not name:
        name = " ".join(l.text for l in ocr.read_white(frame, CARD_TITLE, scale=2)).strip().upper()
    trophies = verified_points["trophies"] if verified_points else card_trophies(frame)
    if not name or trophies is None:
        return None
    cls_text = " ".join(l.text for l in ocr.read_white(frame, CARD_CLASS, scale=2))
    return {"name": name, "class": class_of(cls_text), "class_text": cls_text.upper(),
            "prestige": verified_points["prestige"] if verified_points else prestige_digit(frame),
            "trophies": trophies}


class Stats:
    """Сколько кубков и за сколько матчей бот набрал каждым бойцом: по этому выбирается, кем играть."""

    def __init__(self, path):
        self.path = path
        self.data = {}
        try:
            self.data = {ocr.normalize(k): v for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError, AttributeError):
            pass

    def add(self, name, gain, matches):
        if matches <= 0:
            return
        row = self.data.setdefault(ocr.normalize(name), {"gain": 0, "matches": 0})
        # Память о предыдущем темпе уменьшается вдвое за 12 матчей, независимо от частоты проверок.
        previous = row["gain"] / row["matches"] if row["matches"] else gain / matches
        weight = 0.5 ** (matches / 12)
        row["recent"] = weight * row.get("recent", previous) + (1 - weight) * gain / matches
        row["gain"] += gain
        row["matches"] += matches
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        temp.replace(self.path)

    def rate(self, name, known_after):
        """Среднее за всю историю после накопления достаточного числа матчей."""
        row = self.data.get(ocr.normalize(name))
        return row["gain"] / row["matches"] if row and row["matches"] >= max(known_after, 1) else None

    def estimate(self, name, known_after, class_rate):
        """Плавно перейти от класса к личной статистике, учитывая изменения темпа."""
        row = self.data.get(ocr.normalize(name))
        if not row or not row["matches"]:
            return class_rate
        average = row["gain"] / row["matches"]
        speed = (average + row.get("recent", average)) / 2
        confidence = min(row["matches"] / max(1, known_after), 1)
        return class_rate + (speed - class_rate) * confidence


class Roster:
    def __init__(self, path):
        self.path = path
        self.brawlers = {}  # имя -> dict
        self.unreadable = []
        self.web_count = self.web_total = None
        self.updated = None
        self.load()

    def load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            entries, unreadable = {}, []
            for b in data["brawlers"]:
                if (isinstance(b, dict) and isinstance(b.get("name"), str) and b["name"].strip()
                        and isinstance(b.get("prestige"), int) and b["prestige"] >= 0
                        and isinstance(b.get("trophies"), int) and 0 <= b["trophies"] <= 1000):
                    entries[b["name"]] = b
                else:
                    unreadable.append(b)
            self.brawlers, self.unreadable = entries, unreadable
            self.updated = data.get("updated")
            self.web_count, self.web_total = data.get("web_count"), data.get("web_total")
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def recognized(self, cfg):
        """Для пульта исключить старые названия скинов и дубли. Исходную историю не удалять."""
        names = catalog(cfg)
        unique = {}
        for b in self.brawlers.values():
            key = ocr.normalize(b["name"])
            if key and (key in names or b.get("verified")):
                if key not in unique or b.get("verified"):
                    unique[key] = dict(b, name=names.get(key, b["name"]))
        return sorted(unique.values(), key=total)

    def sync(self, rows, count, points):
        """Для выбора показывать только проверенные числа. Старую историю сохранить отдельно."""
        backup = self.path.with_name("roster.before-site.json")
        if self.path.is_file() and not backup.exists():
            shutil.copyfile(self.path, backup)
        # Индекс строится один раз на весь профиль. Как и get(), берём первую запись.
        previous = {}
        for name, old in self.brawlers.items():
            previous.setdefault(ocr.normalize(name), old)
        current = {row["name"]: dict(previous.get(key, {}), **row) for key, row in rows.items()}
        if current != self.brawlers or (count, points) != (self.web_count, self.web_total):
            self.web_count, self.web_total = count, points
            self.brawlers = current
            self.save()

    def save(self):
        self.updated = datetime.now().strftime("%Y-%m-%d %H:%M")
        data = {"updated": self.updated, "brawlers": sorted(self.brawlers.values(), key=total) + self.unreadable}
        if self.web_count:
            data.update(web_count=self.web_count, web_total=self.web_total)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        temp.replace(self.path)

    def get(self, name):
        norm = ocr.normalize(name)
        for key, b in self.brawlers.items():
            if ocr.normalize(key) == norm:
                return b
        return None

    def update(self, info):
        old = self.get(info["name"])
        if old:
            if old == info:
                return
            old.update(info)
        else:
            self.brawlers[info["name"]] = info
        self.save()

