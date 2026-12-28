"""Проверка игрового профиля и загрузка публичной страницы BrawlStats."""
import json
import re
import time
import subprocess
from pathlib import Path
from collections import Counter

import cv2
from . import ocr
from .log import log

TAG = re.compile(r"#[0289PYLQGRJCUV]{3,14}")
_TAG_IN_TEXT = re.compile(TAG.pattern + r"(?![A-Z0-9])")
_TAG_CHARS = str.maketrans("РУСОВАЕO", "PYCOBAE0")

# Локализуем по ID портрета на странице, а не по позиции в ответе.
_IDS = {
    0: "ШЕЛЛИ|КОЛЬТ|БУЛЛ|БРОК|РИКО|СПАЙК|БАРЛИ|ДЖЕССИ|НИТА|ДИНАМАЙК",
    10: "ЭЛЬ ПРИМО|МОРТИС|ВОРОН|ПОКО|БО|ПАЙПЕР|ПЭМ|ТАРА|ДЭРРИЛ|ПЕННИ",
    20: "ФРЭНК|ДЖИН|ТИК|ЛЕОН|РОЗА|КАРЛ|БИБИ|8-БИТ|СЭНДИ|БЕА",
    30: "ЭМЗ|МИСТЕР П.|МАКС||ДЖЕКИ|ГЭЙЛ|НАНИ|СПРАУТ|ВОЛЬТ|КОЛЕТТ",
    40: "АМБЕР|ЛУ|БАЙРОН|ЭДГАР|ГАВС|СТУ|БЕЛЛЬ|СКУИК|ГРОМ|БАЗЗ",
    50: "ГРИФФ|ЭШ|МЭГ|ЛОЛА|ФЭНГ||ЕВА|ДЖАНЕТ|БОННИ|ОТИС",
    60: "СЭМ|ГАС|БАСТЕР|ЧЕСТЕР|ГРЕЙ|МЭНДИ|R-T|ВИЛЛОУ|МЭЙСИ|ХЭНК",
    70: "КОРДЕЛИУС|ДАГ|ПЕРЛ|ЧАК|ЧАРЛИ|МИКО|КИТ|ЛАРРИ И ЛОРИ|МЕЛОДИ|АНДЖЕЛО",
    80: "ДРАКО|ЛИЛИ|БЕРРИ|КЛЭНСИ|МО|КЭНДЗИ|ШЕЙД|ДЖУДЖУ||МИПЛ",
    90: "ОЛЛИ|ЛУМИ|ФИНКС|ДЖЭ ЁН|КАДЗЭ|АЛЛИ|ТРАНК|МИНА|ЗИГГИ|ПИРС",
    100: "ДЖИДЖИ|ГЛОУИ|СИРИУС|НАДЖИЯ|ДАМИАН|СТАРР НОВА|БОЛТ|НОРИ|ВЕНДИ|КОСМО",
    110: "ВИНС|ГРОМОЖАБЫ|РЭЙ|РУБИ",
}
NAMES = {16000000 + start + i: name for start, row in _IDS.items()
         for i, name in enumerate(row.split("|")) if name}


def read_tag(frame):
    # Убираем синюю подложку. Работает и с короткими тегами.
    crop = frame[220:255, :184]
    votes = Counter()
    for level in (None, 108, 116):
        img = crop if level is None else cv2.cvtColor(
            cv2.inRange(crop[:, :, 1], level, 255), cv2.COLOR_GRAY2BGR)
        for scale in (1.5, 2, 3):
            candidates = set()
            for line in ocr.read(img, scale=scale):
                candidates.update(_TAG_IN_TEXT.findall(line.text.upper().translate(_TAG_CHARS)))
            # Один проход даёт не больше одного голоса. Пять из девяти —
            # большинство, оставшиеся проходы уже не изменят результат.
            if len(candidates) == 1:
                tag = candidates.pop()
                votes[tag] += 1
                if votes[tag] >= 5:
                    return tag
    if votes:
        tag, count = votes.most_common(1)[0]
        if count >= 3 and count > sum(votes.values()) / 2:
            return tag


def read_profile_total(frame):
    """Белые цифры без оранжевого кубка слева и строки рекорда снизу."""
    votes = Counter()
    for scale in (1, 1.5, 2):
        lines = ocr.read_white(frame, (700, 112, 912, 177), scale=scale)
        if len(lines) != 1:
            continue
        text = lines[0].text.replace(" ", "")
        if re.fullmatch(r"[0-9]{1,7}", text):
            votes[text] += 1
            if votes[text] >= 2:
                return int(text)
    return None


def identify(menu):
    """Два кадра своего профиля. При сбое не подставлять прошлый тег."""
    first = menu.win.grab()
    if first is None or not menu.win.is_foreground() or not menu.locate("lobby", first):
        log("Проверка профиля отложена — лобби не видно.")
        return None
    menu.ctl.click(89, 52)
    seen = False
    tag_seen = False
    previous = None
    votes = Counter()
    for _ in range(7):
        time.sleep(0.25)
        menu.ctl._check_gate()
        frame = menu.win.grab()
        # AndroidWindow возвращает тот же массив, пока декодер не выдал новый кадр.
        if frame is None or frame is previous:
            continue
        previous = frame
        title = "".join(l.text for l in ocr.read(frame, (564, 48, 950, 99), scale=1.5))
        if "ПУТЬКСЛАВЕ" not in ocr.normalize(title):
            continue
        seen = True
        tag = read_tag(frame)
        if not tag:
            continue
        tag_seen = True
        shown = read_profile_total(frame)
        if shown is not None:
            pair = tag, shown
            votes[pair] += 1
            if votes[pair] >= 2:
                break
    if not menu.win.is_foreground():
        return None
    if seen:
        menu.ctl.click(*menu.cfg["back_button"])
    if not menu.wait_for("lobby", 4):
        log("После проверки профиля не видно лобби.")
        return None
    if not seen:
        log("Не вижу вкладку «Путь к славе» в профиле.")
        return None
    if not votes:
        log("В профиле не читаются общие кубки." if tag_seen else "В профиле не читается тег.")
        return None
    pair, n = votes.most_common(1)[0]
    if n < 2 or len(votes) != 1:
        log("Не удалось подтвердить одинаковые тег и кубки на двух кадрах.")
        return None
    last = menu.win.grab()
    if last is None or not menu.locate("lobby", last):
        return None
    if cv2.matchTemplate(last[70:98, 45:135], first[74:94, 49:131], cv2.TM_CCOEFF_NORMED).max() < .9:
        log("Ник в лобби до и после проверки не совпал.")
        return None
    return pair


def score(b):
    """На карточке 1.3K, но в подсказке — точный остаток до следующего прайма."""
    level = b["prestige"]
    if type(level) is not int or not 0 <= level < 1000:
        raise ValueError("Неверный прайм")
    label = b["display"].replace(",", "")
    tip = re.fullmatch(r"([0-9]{1,4}) troph(?:y|ies) to Prestige ([0-9]+)", b["progress"], re.I)
    if tip:
        remaining, next_level = map(int, tip.groups())
        if remaining > 1000 or next_level != level + 1:
            raise ValueError("Противоречивый прогресс")
        value = next_level * 1000 - remaining
    else:
        value = None
    if re.fullmatch("[0-9]{1,7}", label):
        if value is not None and value != int(label):
            raise ValueError("Число и прогресс расходятся")
        value = int(label)
    elif not (re.fullmatch(r"[0-9]+(?:[.][0-9])?K", label) and value is not None
              and abs(float(label[:-1]) * 1000 - value) <= 50):
        raise ValueError("Только округлённое число")
    local = value - level * 1000
    if not 0 <= local <= 1000:
        raise ValueError("Кубки не соответствуют прайму")
    return local


def parse(data, tag, shown):
    if not isinstance(data, dict) or data.get("tag") != tag or data.get("trophies") != shown:
        raise ValueError("Профиль не совпадает с игрой или сайт ещё не обновился")
    count = data["count"]
    if type(count) is not int or not 0 < count <= 1000 or not 0 < len(data["brawlers"]) <= count:
        raise ValueError("Неверное количество бойцов")
    rows, seen = {}, set()
    for b in data["brawlers"]:
        ident = b["id"]
        if type(ident) is not int or ident in seen:
            raise ValueError("Повторная карточка")
        seen.add(ident)
        name = NAMES.get(ident) or b["name"].strip().upper()
        norm = ocr.normalize(name)
        if not norm or norm in rows:
            raise ValueError("Неоднозначное имя")
        try:
            local = score(b)
        except ValueError:
            continue
        rows[norm] = dict(name=name, id=ident, prestige=b["prestige"], trophies=local,
                          verified=True, power=b.get("power"))
    summed = sum(r["trophies"] + 1000 * r["prestige"] for r in rows.values())
    if not rows or summed > shown or (len(rows) == count and summed != shown):
        raise ValueError("Сумма кубков не совпала")
    return rows


def load_page(tag):
    if not TAG.fullmatch(tag):
        raise ValueError("Некорректный тег")
    helper = Path(__file__).parent / "webview" / "ProfilePage.exe"
    res = subprocess.run([str(helper), tag[1:]], capture_output=True, timeout=16,
                         creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    return json.loads(res.stdout)


class Sync:
    def __init__(self):
        self.next_try = {}
        self.invalidate()

    def invalidate(self):
        self.last = None
        self.count = None

    def fetch(self, tag, shown):
        self.count = None
        if not TAG.fullmatch(tag) or time.monotonic() < self.next_try.get(tag, 0):
            return {}
        if self.last and self.last[:2] == (tag, shown) and time.monotonic() < self.last[2]:
            self.count = self.last[4]
            return self.last[3]
        self.last = None
        try:
            data = load_page(tag)
            if (isinstance(data, dict) and data.get("tag") == tag
                    and type(data.get("trophies")) is int and data["trophies"] != shown):
                log(f"Кубки расходятся. В игре {shown}, на BrawlStats {data['trophies']}. Данные сайта не использую.")
                self.next_try[tag] = time.monotonic() + 30
                return {}
            rows = parse(data, tag, shown)
            self.count = data["count"]
            self.last = (tag, shown, time.monotonic() + 55, rows, self.count)
            log(f"BrawlStats: точные кубки для {len(rows)} из {self.count} бойцов. Всего на аккаунте {shown}.")
            if len(rows) < self.count:
                log(f"Без точных данных на сайте осталось бойцов — {self.count - len(rows)}. "
                    "При выборе по плану проверю их карточки в игре.")
            return rows
        except FileNotFoundError:
            log("Не установлен модуль ProfilePage. Проверь комплект программы.")
        except (OSError, subprocess.SubprocessError):
            log("Не удалось открыть профиль BrawlStats. Проверь подключение и Microsoft Edge WebView2.")
        except (ValueError, TypeError, KeyError, AttributeError):
            log("BrawlStats ещё не обновился или профиль не совпал с игрой.")
        self.next_try[tag] = time.monotonic() + 30
        return {}
