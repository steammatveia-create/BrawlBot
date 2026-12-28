"""Действия в меню игры: выбрать бойца, режим, прочитать квесты, заглушить приглашения.
Каждое действие начинается и заканчивается в лобби. Кнопки ищутся шаблонами или по тексту (OCR)."""
import re
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
import pydirectinput
import win32clipboard

from . import ocr
from .log import log
from .roster import CARD_INTRO, CARD_NAME, CARD_TITLE, clean_name, read_card, total
from .vision import Template, load_image

# Как называется вариант Столкновения в лобби под «ИГРАТЬ» (кнопки выбора — шаблоны showdown_*)
SHOWDOWN = {"solo": "ОДИНОЧНОЕ", "duo": "ПАРНОЕ", "trio": "ТРОЙНОЕ"}
MODE_LABEL = (480, 628, 940, 668)    # название режима в лобби
MAP_LABEL = (480, 667, 940, 700)     # имя карты под ним, зелёным (выше — значок «НОВИНКА!»)
SORT_LABEL = (465, 22, 670, 55)
CARD_ROWS = (190, 384, 578)  # три строки, горизонтально список сдвигается
LOBBY_TROPHIES = (560, 98, 700, 142)  # без панели снаряжения счётчик сдвигается вправо
LOBBY_SCALES = (1.5, 3, 4)  # на масштабе 2 OCR часто не видит это число совсем: 39 кадров из 60
LOBBY_READS = 3             # сколько кадров лобби прочитать
LOBBY_VOTES = 3             # число голосов за кубки аккаунта
ACCOUNT_TROPHIES = (235, 22, 370, 60)  # кубки всего аккаунта в лобби: со значком кубка, без него цифры читаются хуже
ACCOUNT_SCALES = (1.5, 2, 3, 4)
ACCOUNT_DIGITS = (270, 22, 370, 60)  # только цифры, без значка кубка: чтобы их пересчитать
THIN_DIGIT = 10      # единица уже этого, остальные цифры шире
QUEST_SKIP = ("РАНГОВ", "КОМАНД", "ДРУЗ", "КЛУБ")  # квесты, которые бот выполнить не может
MODE_TABS = (0, 650, 1280, 720)  # вкладки внизу экрана выбора режима
MODE_PAGES = 4  # первая страница и не более трёх коротких свайпов
MODE_BUDGET = 12
CLIPBOARD_SYNC = 3.0  # столько секунд BlueStacks получает новый буфер обмена: сразу вставляется старый текст
SELECT_LABEL = (60, 625, 310, 695)


@dataclass
class Quest:
    text: str
    brawlers: list = field(default_factory=list)
    progress: float = None  # доля выполненного по полоске прогресса; None — не разглядели

    @property
    def key(self):
        """Один и тот же квест, прочитанный OCR чуть по-разному на соседних страницах."""
        verb = ocr.normalize(self.text)[:6]
        return verb + "|" + ",".join(sorted(ocr.normalize(b) for b in self.brawlers))


def _mode_strip(frame):
    """Миниатюра области карточек без таймеров, заголовков и вкладок."""
    return cv2.resize(frame[180:610, 30:1250], (122, 43), interpolation=cv2.INTER_AREA)


def _same_strip(a, b):
    # Мелкие анимации персонажей и блеск на карточках не считаем прокруткой.
    return (cv2.absdiff(a, b).max(axis=2) > 40).mean() < 0.12


def _end_of_modes(frame):
    # За последней картой остаётся широкая синяя полоса без рамок и текста.
    edge = cv2.cvtColor(frame[150:610, 1180:1270], cv2.COLOR_BGR2HSV)
    return (cv2.inRange(edge, (96, 170, 90), (122, 255, 255)) > 0).mean() > 0.98


def _mute_state(hsv, point, switch=False):
    """True — включено, False — уверенно выключено, None — не трогать."""
    x, y = point
    if switch:
        # У «Блокировать предложения дружить» цветная половина активна.
        left = hsv[y-28:y+25, x-32:x+32]
        right = hsv[y-28:y+25, x+49:x+111]
        if not left.size or not right.size:
            return None
        green = (cv2.inRange(left, (35, 115, 135), (85, 255, 255)) > 0).mean()
        red = ((cv2.inRange(right, (0, 120, 145), (9, 255, 255)) |
                cv2.inRange(right, (170, 120, 145), (179, 255, 255))) > 0).mean()
        if green > 0.30 and red < 0.1:
            return True
        if red > 0.30 and green < 0.1:
            return False
        return None
    # Пустая круглая кнопка синяя с тёмным ободком. Даже маленькая
    # галочка, таймер или наложенное окно исключают повторный клик.
    tile = hsv[y-18:y+19, x-18:x+19]
    if tile.shape[:2] != (37, 37):
        return None
    yy, xx = np.ogrid[-18:19, -18:19]
    r2 = yy**2 + xx**2
    core = r2 <= 12**2
    rim = (r2 >= 14**2) & (r2 <= 17**2)
    blue = cv2.inRange(tile, (103, 180, 60), (118, 255, 199))
    if (blue[core] > 0).mean() > 0.98 and (tile[:, :, 2][rim] < 115).mean() > 0.35:
        return False
    if (tile[:, :, 2][core] > 205).mean() > 0.20:
        return True
    return None


def _invite_state(hsv, point, switch):
    if switch:
        return _mute_state(hsv, point, True)
    # Уважаем и более короткий срок, если он уже выбран пользователем.
    x, y = point
    states = [_mute_state(hsv, (x, y - offset)) for offset in (0, 63, 126)]
    if True in states:
        return True
    return None if None in states else False


class Menu:
    def __init__(self, cfg, root, win, ctl, names=()):
        self.cfg = cfg
        self.win = win
        self.ctl = ctl
        self.tpl = {name: Template(root / t["template"], t.get("threshold", 0.8), t.get("region"))
                    for name, t in cfg["templates"].items()}
        # Карточка разблокировки сдвигает заголовок «БОЙЦОВ» вправо.
        if "list" in self.tpl:
            self.tpl["list"].region = (110, 70, 970, 125)
        self.tank_label = _white(load_image(root / cfg["tank_label"]))
        self.social_title = Template(root / "templates/social_title.png", 0.80, (500, 60, 800, 120))
        self.names = {ocr.normalize(n): clean_name(n) for n in names}
        self.site_rows = {}
        self.site_gap = None  # (число недостающих бойцов, сумма их кубков) для текущего профиля
        self.current = None  # имя выбранного бойца, если его выбирал бот
        self.locked = set()

    # --- общие приёмы ---

    def locate(self, name, frame):
        """На узкой кнопке сортировки шрифт меняется, проверяем полную надпись."""
        if frame is None:
            return None
        pos = self.tpl[name].find(frame)
        if name == "sorted" and not pos:
            for line in ocr.read_white(frame, SORT_LABEL, scale=2):
                if ocr.normalize(line.text) == "МЕНЬШЕВСЕГОТРОФЕЕВ":
                    return line.x, line.y
        return pos

    def wait_for(self, name, timeout):
        """Ждать, пока на экране появится элемент по шаблону; его центр или None."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.ctl._check_gate()
            frame = self.win.grab()
            pos = self.locate(name, frame)
            if pos:
                return pos
            time.sleep(0.3)
        return None

    def find_text(self, words, region=None, timeout=4.0):
        """Ждать на экране строку, где есть одно из слов; строка (с координатами) или None."""
        words = [ocr.normalize(w) for w in ([words] if isinstance(words, str) else words)]
        end = time.monotonic() + timeout
        while True:
            self.ctl._check_gate()
            frame = self.win.grab()
            if frame is not None:
                for line in ocr.read(frame, region):
                    if any(w in ocr.normalize(line.text) for w in words):
                        return line
            if time.monotonic() >= end:
                return None
            time.sleep(0.4)

    def click_text(self, words, region=None, timeout=4.0, wait=1.5):
        line = self.find_text(words, region, timeout)
        if line:
            self.ctl.click(line.x, line.y)
            time.sleep(wait)
        return line

    def home(self):
        """Вернуться в лобби кнопкой «домой», а если не помогло — «назад» (Esc)."""
        if self.locate("lobby", self.win.grab()):
            return True
        self.ctl.click(*self.cfg["home_button"])
        for _ in range(3):
            if self.wait_for("lobby", 4):
                return True
            self.ctl.press("esc")
        return bool(self.wait_for("lobby", 3))

    def card_info(self, frame, points=None):
        """Страница бойца -> dict (имя, класс, прайм, кубки) или None."""
        info = read_card(frame, points) if points else read_card(frame)
        if info and self._card_key(info["name"]) not in self.names:
            # На светлом фоне за плашкой OCR иногда дописывает символ справа.
            # Перечитываем только имя. Два независимых масштаба должны совпасть.
            votes = Counter()
            for region, scale in ((CARD_NAME, 1.5), (CARD_NAME, 4), (CARD_NAME, 3.5),
                                  (CARD_TITLE, 2), (CARD_TITLE, 3),
                                  (CARD_INTRO, 2), (CARD_INTRO, 3)):
                # Имя бывает в первой строке, а во второй только название скина.
                lines = ocr.read_white(frame, region, scale=scale)
                if region == CARD_INTRO:
                    # Описание часто начинается с настоящего имени. Только
                    # целые слова в начале, иначе «Болт» подтвердит «Бо».
                    words = lines[0].text.split() if lines else []
                    keys = {ocr.normalize(" ".join(words[:i])) for i in range(1, min(3, len(words)) + 1)}
                else:
                    keys = {ocr.normalize(line.text) for line in lines}
                    keys.add(ocr.normalize(" ".join(line.text for line in lines)))
                known = keys.intersection(self.names)
                if len(known) == 1:
                    key = known.pop()
                    votes[key] += 1
                    if votes[key] >= 2:
                        info["name"] = self.names[key]
                        break
                if len(votes) > 1:
                    break
        if info and info["class"] == "unknown":
            # OCR иногда путает «ТАНК» с «ТДНК» — тогда проверяем слово шаблоном
            x1, y1, x2, y2 = self.cfg["class_region"]
            res = cv2.matchTemplate(_white(frame[y1:y2, x1:x2]), self.tank_label, cv2.TM_CCOEFF_NORMED)
            if res.max() >= 0.7:
                info["class"] = "tank"
        return info

    def lobby_trophies(self):
        """На двух разных кадрах должно совпасть число, подтверждённое несколькими масштабами."""
        votes = Counter()
        for _ in range(LOBBY_READS):
            frame = self.win.grab()
            if self.locate("lobby", frame):
                value = _lobby_number(frame)
                if value is not None:
                    votes[value] += 1
                    if votes[value] >= 2:
                        return value
            time.sleep(0.2)
        return None

    def map_name(self):
        """Имя карты в лобби или пустая строка."""
        frame = self.win.grab()
        return " ".join(line.text for line in ocr.read(frame, MAP_LABEL)) if frame is not None else ""

    def account_trophies(self):
        """Кубки всего аккаунта в лобби; None — не разглядели. OCR чаще всего теряет первую единицу (15706 вместо 115706),
        поэтому короткое число, которым заканчивается более длинное, считается за него, а если единицу не прочитал никто,
        она видна по числу цифр на экране."""
        votes = Counter()
        widths = []
        for _ in range(LOBBY_READS):
            frame = self.win.grab()
            if frame is not None:
                widths = ocr.gold_digits(frame, ACCOUNT_DIGITS)
            for scale in ACCOUNT_SCALES if frame is not None else ():
                for line in ocr.read_gold(frame, ACCOUNT_TROPHIES, scale=scale):
                    votes.update(re.findall(r"\d{3,}", line.text)[:1])
            time.sleep(0.2)
        merged = {n: sum(count for m, count in votes.items() if n.endswith(m)) for n in votes}
        if not merged:
            return None
        best = max(merged, key=lambda n: (merged[n], len(n)))
        if merged[best] < LOBBY_VOTES:
            return None
        lost = len(widths) - len(best)
        if lost > 0 and all(w < THIN_DIGIT for w in widths[:lost]):
            best = "1" * lost + best
        return int(best)

    def first_card_name(self):
        """Имя бойца на первой карточке открытого списка."""
        return self.list_card_name(0)

    def list_card_name(self, index, frame=None):
        """Имя бойца на карточке открытого списка (index по порядку списка: он идёт по столбцам из 3 строк)."""
        if frame is None:
            frame = self.win.grab()
        pos = _card_pos(index, frame)
        box = _name_box(frame, pos) if pos else None
        if not box:
            return ""
        votes = Counter()
        for scale in (2, 3, 3.5, 2.5, 4, 1.5):
            name = clean_name(" ".join(l.text for l in ocr.read_white(frame, box, scale=scale)))
            known = self.names.get(ocr.normalize(name))
            if known:
                return known
            if name:
                votes[name] += 1
        # Windows иногда вообще не видит строку из двух букв. Сверяем
        # три копии надписи и принимаем только полное совпадение с каталогом.
        x1, y1, x2, y2 = box
        if x2 - x1 <= 55:
            repeated = cv2.hconcat([frame[y1:y2, x1:x2]] * 3)
            region = (0, 0, repeated.shape[1], repeated.shape[0])
            for scale in (3, 4):
                text = ocr.normalize("".join(l.text for l in ocr.read_white(repeated, region, scale=scale)))
                key = text[:len(text) // 3]
                if key in self.names and text == key * 3:
                    return self.names[key]
        if votes:
            name, count = votes.most_common(1)[0]
            if count >= 2:
                return name
        return ""

    # --- бойцы ---

    def _open_brawlers(self):
        if not self.home():
            return False
        frame = self.win.grab()
        if not self.locate("lobby", frame):
            return False
        pos = self.locate("brawlers", frame) if "brawlers" in self.tpl else None
        self.ctl.click(*(pos or self.cfg["brawlers_button"]))
        return bool(self.wait_for("list", 6) and self._align_list())

    def _align_list(self):
        for attempt in range(3):
            header = self.locate("list", self.win.grab())
            if not header:
                return None
            if header[0] <= 450:
                return header
            if attempt == 2:
                return None
            # Двигаем сетку портретов, не касаясь цены разблокировки.
            distance = min(395, round((header[0] - 270) * 0.76))
            log("Пролистываю карточку разблокировки до первых бойцов")
            self.ctl.drag(1040, 380, 1040 - distance, 380)
            time.sleep(0.85)

    def _inspect_card(self, index, name, wanted=None):
        """Сверить список и страницу до нажатия «Выбрать». У закрытых бойцов эту кнопку не нажимаем."""
        frame = self.win.grab()
        target = _card_pos(index, frame)
        if not target or not self.locate("list", frame):
            return None
        actual = self.list_card_name(index, frame)
        if not actual or self._card_key(actual) != self._card_key(name):
            log(f"Карточки сместились, ждал «{name}», вижу «{actual}»")
            return None
        badge = _grid_prestige(frame, target)
        points = self.site_rows.get(self._card_key(actual))
        missing = bool(self.site_rows and not points)
        if missing:
            # Только в отсортированном списке плана. Для поиска по имени нужны данные сайта.
            if wanted is not None or self.site_gap is None or badge is None:
                return None
            log(f"«{actual}» нет в данных BrawlStats, сверяю кубки на карточке в игре")
        self.ctl.click(*target)
        self.wait_for("select", 3)
        for _ in range(3):
            page = self.win.grab()
            pos = self.locate("select", page)
            if page is None:
                continue
            if not pos and not _already_selected(page):
                label = " ".join(line.text for line in ocr.read_white(page, (0, 545, 550, 718), scale=2))
                if "РАЗБЛОКИР" in ocr.normalize(label):
                    self.locked.add(ocr.normalize(wanted or name))
                log(f"«{name}» недоступен или нет кнопки выбора, пропускаю")
                return None
            info = self.card_info(page, points) if points else self.card_info(page)
            if not info or (not points and badge is not None and badge != info["prestige"]):
                time.sleep(0.35)
                continue
            confirmed = self._identity(actual, info["name"], wanted, strict=missing)
            if not confirmed or (points and ocr.normalize(confirmed) != ocr.normalize(points["name"])):
                log(f"Имя не подтверждено. В списке «{actual}», на странице «{info['name']}»")
                return None
            if missing:
                count, remaining = self.site_gap
                if total(info) > remaining or (count == 1 and total(info) != remaining):
                    log(f"Кубки «{actual}» не совпадают с суммой профиля, пропускаю")
                    return None
            return dict(info, name=confirmed, verified=True)
        log(f"Не удалось подтвердить прайм и кубки «{name}», пропускаю")
        return None

    def _card_key(self, text):
        """Исправлять только однозначные ошибки чтения букв на карточках."""
        key = ocr.normalize(text)
        if key in self.names or len(key) < 4:
            return key
        # ШЕИД / ЩЕЙД и ПДИПЕР. Не меняем ввод пользователя или текст других экранов.
        fold = str.maketrans("ЙЩД", "ИША")
        # Слева от имени может попасть часть портрета или иконки.
        folded = key.translate(fold)
        matches = [k for k in self.names if k.translate(fold) == folded or
                   (len(k) >= 3 and k.translate(fold) == folded[1:])]
        return matches[0] if len(matches) == 1 else key

    def _identity(self, listed, title, wanted=None, *, strict=False):
        """На странице вместо имени может быть скин. Разные известные имена всегда означают ошибку."""
        a, b = self._card_key(listed), self._card_key(title)
        if not a or not b or (a != b and (strict or (a in self.names and b in self.names))):
            return None
        if wanted:
            expected = ocr.normalize(wanted)
            # Вторая строка названия скина может содержать только часть имени.
            if a == expected and b not in self.names and len(b) >= 4 and expected.endswith(b):
                if sum(k.endswith(b) for k in self.names) == 1:
                    return self.names.get(expected, clean_name(wanted))
            if a != ocr.normalize(listed) and b != expected:
                return None  # исправленное имя списка требует подтверждения на странице
            if expected not in (a, b) or (a in self.names and a != expected):
                return None
            if b in self.names and b != expected:
                return None
        if a in self.names:
            return self.names[a]
        if b in self.names and (_same_name(listed, title) or
                                (wanted and b == expected and _name_fragment(a, b))):
            return self.names[b]
        if a == b and 2 <= len(a) <= 16:
            return clean_name(listed)
        return None

    def _confirm_card(self, info):
        """Подтвердить выбор по переходу в лобби. Одной записи о прошлом выборе недостаточно."""
        if not info:
            return None
        page = self.win.grab()
        points = self.site_rows.get(ocr.normalize(info["name"]))
        fresh = self.card_info(page, points) if points else self.card_info(page)
        if not fresh:
            time.sleep(0.35)
            page = self.win.grab()
            fresh = self.card_info(page, points) if points else self.card_info(page)
        pos = self.locate("select", page)
        missing = bool(self.site_rows and not points)
        if (not fresh or info["prestige"] != fresh["prestige"] or info["trophies"] != fresh["trophies"]
                or not self._identity(info["name"], fresh["name"], strict=missing)):
            log("Карточка изменилась перед выбором, проверю список заново")
            return None
        if pos:
            self.ctl.click(*pos)
            if not self.wait_for("lobby", 5):
                log("После нажатия «Выбрать» нет лобби, выбор не засчитываю")
                return None
        elif page is None or not _already_selected(page) or not self.home():
            return None
        shown = None if points else self.lobby_trophies()
        if shown is not None and shown != info["trophies"]:
            time.sleep(0.6)
            if self.lobby_trophies() != info["trophies"]:
                log(f"Кубки «{info['name']}» не совпали с лобби, выбор не засчитываю")
                return None
        self.current = info["name"]
        log(f"Боец: {info['name']} ({info.get('class_text', '?')}), прайм {info['prestige']}, кубков {info['trophies']}")
        return info

    def _back_to_list(self):
        if not self.locate("list", self.win.grab()):
            self.ctl.click(*self.cfg["back_button"])
        return bool(self.wait_for("list", 4) and self.wait_for("sorted", 3))

    def open_sorted_list(self):
        """Список бойцов с сортировкой «Меньше всего трофеев» (с учётом прайма) и без текста поиска."""
        if not self._open_brawlers():
            return False
        self._clear_search()
        if not self.wait_for("sorted", 3):
            log("Ставлю сортировку «Меньше всего трофеев»")
            self.ctl.click(*self.cfg["sort_button"])
            time.sleep(1.5)
            self.ctl.click(*self.cfg["sort_fewest"])
            if not self.wait_for("sorted", 4):
                self.home()
                return False
            time.sleep(0.7)  # дождаться перестановки карточек под уже сменившимся заголовком
        # При возврате игра иногда сохраняет прокрутку. В начале списка заголовок отступает от края.
        for attempt in range(4):
            header = self._align_list()
            if not header or self.locate("search_clear", self.win.grab()):
                return False
            if header[0] > 230:
                return True
            if attempt < 3:
                self.ctl.drag(225, 380, 1100, 380)
                time.sleep(1.0)
        log("Начало списка не видно, не могу подтвердить минимум")
        return False

    def select_least_trophies(self, skip=(), choose=None, observe=None):
        """Сначала проверить минимум. Варианты той же ступени сверять до выбора, пока список открыт."""
        if not self.open_sorted_list():
            self.home()
            return None
        try:
            frame = self.win.grab()
            if not self.locate("sorted", frame) or self.locate("search_clear", frame):
                return None
            skip = {ocr.normalize(s) for s in skip} | self.locked
            visible = {}
            for index in range(9):
                name = self.list_card_name(index, frame)
                if name and ocr.normalize(name) not in skip:
                    visible.setdefault(name, index)

            for name, index in visible.items():
                first = self._inspect_card(index, name)
                if not first:
                    if not self._back_to_list():
                        return None
                    continue
                if observe:
                    observe(dict(first))
                if choose is None:
                    return self._confirm_card(first)
                limit, preferred = choose(first, [n for n, i in visible.items() if i > index])
                if total(first) >= limit:
                    return first  # минимум уже у потолка, не нужно менять бойца
                for other in preferred:
                    if not self._back_to_list():
                        return None
                    candidate = self._inspect_card(visible[other], other)
                    if candidate and observe:
                        observe(dict(candidate))
                    if candidate and total(first) <= total(candidate) < limit:
                        return self._confirm_card(candidate)
                    if candidate:
                        log(f"«{other}» уже вне текущей ступени ({total(candidate)}), ищу дальше")
                if preferred:
                    if not self._back_to_list():
                        return None
                    current = self._inspect_card(index, name)
                    if not current or current["name"] != first["name"] or total(current) != total(first):
                        return None
                    first = current
                return self._confirm_card(first)
            return None
        finally:
            self.home()

    def _search_result(self, frame, name):
        """Полное совпадение важнее первого результата и похожих имён."""
        want = ocr.normalize(name)
        candidates = []
        for index in range(9):
            if index and _card_pos(index, frame) is None:
                continue
            found = self.list_card_name(index, frame)
            actual = self._card_key(found)
            if want and ocr.normalize(found) == want:
                return index, found
            if actual and (actual == want or (actual not in self.names and
                           (_same_name(found, name) or _name_fragment(actual, want)))):
                candidates.append((index, found))
        return candidates[0] if len(candidates) == 1 else None

    def select_by_name(self, name):
        """Найти бойца поиском по имени и выбрать его."""
        log(f"Выбираю бойца «{name}»")
        if ocr.normalize(name) in self.locked:
            return None
        if not self._open_brawlers():
            self.home()
            return None
        # Поиск игры не всегда принимает пробелы, дефисы и длинные строки.
        parts = re.findall(r"\w+", name)
        word = max(parts, key=len, default=name)
        query = word[:6] if len(word) >= 3 else name
        for term in (query, name):
            self._clear_search()
            if not self.locate("list", self.win.grab()):
                break
            self.ctl.click(*self.cfg["search_button"])
            time.sleep(1.5)
            self.ctl._check_gate()
            if getattr(self.ctl, "background", False) is True:
                self.ctl.type_text(term)
            else:
                paste(term)
            time.sleep(1.2)
            self.ctl.press("enter")  # в разных раскладках галочка находится в разных местах
            time.sleep(1.5)
            frame = self.win.grab()
            if not self.locate("list", frame) or not self.locate("search_clear", frame):
                continue
            match = self._search_result(frame, name)
            if match:
                index, found = match
                log(f"Поиск «{term}»: карточка {index + 1}, прочитано «{found}»")
                result = self._confirm_card(self._inspect_card(index, found, wanted=name))
                self.home()
                return result
        log(f"Не удалось подтвердить «{name}» среди результатов поиска")
        self._clear_search()
        self.home()
        return None

    def _clear_search(self):
        """Если в списке бойцов остался текст прошлого поиска — стереть его крестиком."""
        pos = self.locate("search_clear", self.win.grab())
        if pos:
            self.ctl.click(*pos)
            time.sleep(1.0)

    # --- режим ---

    def _mode_confirmed(self, variant, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.ctl._check_gate()
            frame = self.win.grab()
            if self.locate("lobby", frame):
                for reader in (ocr.read, ocr.read_white):
                    text = ocr.normalize(" ".join(l.text for l in reader(frame, MODE_LABEL)))
                    if SHOWDOWN[variant] in text and "СТОЛКНОВ" in text:
                        return True
            time.sleep(0.2)
        return False

    def ensure_mode(self, variant):
        """Убедиться, что в лобби выбран нужный вариант Столкновения (solo / duo / trio)."""
        label = SHOWDOWN[variant]
        if self._mode_confirmed(variant, 1):
            return True
        if not self.locate("lobby", self.win.grab()):
            return False
        log(f"Выбираю режим: {label.capitalize()} столкновение")
        self.ctl.click(*self.cfg["mode_button"])
        if not self.click_text("С ТРОФЕЯМИ", MODE_TABS, timeout=5, wait=0.8):
            self.home()
            return False
        if not self._click_showdown_card():
            log("Не нашёл карточку «Столкновение» в списке режимов")
            self.home()
            return False
        pos = self.wait_for(f"showdown_{variant}", 4)
        if not pos:
            log("Не нашёл кнопку варианта Столкновения")
            self.home()
            return False
        time.sleep(0.3)
        pos = self.locate(f"showdown_{variant}", self.win.grab())
        if not pos:
            self.home()
            return False
        self.ctl.click(*pos)
        time.sleep(0.6)
        ok = self._mode_confirmed(variant, 6)
        if not ok:
            log(f"Лобби не подтвердило режим {variant}")
            self.home()
        return ok

    @staticmethod
    def _showdown_pos(frame):
        if frame is None:
            return None
        for reader, region, scale in ((ocr.read_white, (0, 280, 1280, 365), 2),
                                      (ocr.read, (0, 140, 1280, 640), 1)):
            for line in reader(frame, region, scale=scale):
                title = ocr.normalize(line.text)
                if 85 < line.x < 1195 and title in ("СТОЛКНОВЕНИЕ", "СТОЛКНОВЕНИЕ3Х3"):
                    return line.x, line.y
        return None

    @staticmethod
    def _covered_mode(frame):
        # У высоких карт надпись посередине, у парных — сверху и снизу.
        for line in ocr.read(frame, (0, 340, 1280, 440)):
            if ocr.normalize(line.text) == "НОВИНКА" and 95 < line.x < 1185:
                return line.x, line.y
        return None

    def _click_showdown_card(self):
        """Нажать карточку «Столкновение» во вкладке. Искать по надписи: её место меняется, когда в игре
        появляются новые события (например, «Мегабосс» встал первым и сдвинул её вправо)."""
        previous = None
        for page in range(4):
            for attempt in range(4):
                frame = self._mode_frame()
                pos = self._showdown_pos(frame)
                if pos:
                    self.ctl.click(*pos)
                    return True
                if frame is not None and attempt >= 1:
                    break
                time.sleep(0.25)
            if frame is None:
                return False
            opened = set()
            for _ in range(3):
                cover = self._covered_mode(frame)
                if not cover or any(abs(x - cover[0]) < 60 for x in opened):
                    break
                opened.add(cover[0])
                log("Открываю высокую карточку «НОВИНКА!» и проверяю название режима")
                self.ctl.click(*cover)
                for delay in (0.45, 0.4, 0.6):
                    time.sleep(delay)
                    frame = self._mode_frame()
                    if frame is None:
                        return False
                    pos = self._showdown_pos(frame)
                    if pos:
                        self.ctl.click(*pos)
                        return True
            strip = _mode_strip(frame)
            if page == 3 or _end_of_modes(frame) or (previous is not None and _same_strip(previous, strip)):
                break
            previous = strip
            self.ctl.drag(1100, 560, 680, 560, steps=20)
            time.sleep(0.5)
        return False

    # --- квесты ---

    def read_quests(self):
        """Квесты сезона и мегаквест: список Quest. Начинает и заканчивает в лобби."""
        if not self.home():
            return []
        self.ctl.click(*self.cfg["quests_button"])
        if not self.find_text("КВЕСТЫ", (140, 0, 360, 60), timeout=5):
            self.home()
            return []
        time.sleep(1.0)
        quests = {}
        for page in range(3):  # мегаквест и квесты дня, потом две страницы квестов сезона
            frame = self.win.grab()
            for q in _parse_quests(ocr.read(frame, (0, 160, 1280, 690)), frame):
                quests.setdefault(q.key, q)  # одни и те же квесты попадают на соседние страницы
            if page < 2:
                self.ctl.drag(1100, 450, 350, 450)
                time.sleep(1.2)
        self.home()
        return list(quests.values())

    # --- бесплатное ---

    def has_new_modes(self):
        frame = self.win.grab()
        return bool(self.locate("lobby", frame) and any(
            ocr.normalize(line.text) == "НОВИНКА"
            for line in ocr.read(frame, (780, 610, 955, 709), scale=2)))

    def collect_free(self):
        """Карточки «НОВИНКА!» в выборе режима: открыть — дают кредиты. В магазин бот не заходит."""
        log("Собираю кредиты за «НОВИНКА!» в режимах")
        started = time.monotonic()
        try:
            self._collect_new_modes()
        finally:
            log(f"Проверка новинок заняла {time.monotonic() - started:.1f} с")
        self.home()

    def _mode_frame(self):
        self.ctl._check_gate()
        frame = self.win.grab()
        if frame is None or not self.win.is_foreground():
            return None
        if any("СТРОФЕЯМИ" in ocr.normalize(line.text) for line in ocr.read(frame, MODE_TABS)):
            return frame
        return None

    def _collect_new_modes(self):
        if not self.home():
            return
        self.ctl.click(*self.cfg["mode_button"])
        # Начинаем с видимых карточек, без прыжка к началу ленты.
        time.sleep(0.75)
        deadline = time.monotonic() + MODE_BUDGET
        previous = None
        frame = self._mode_frame()
        for page in range(MODE_PAGES):
            if frame is None or time.monotonic() >= deadline:
                return
            stopped = previous is not None and _same_strip(previous, _mode_strip(frame))
            pos = self.locate("new_mode", frame)
            for _ in range(8):
                if not pos:
                    # Карточки могут дорисоваться уже после остановки ленты.
                    time.sleep(0.2)
                    frame = self._mode_frame()
                    if frame is None:
                        return
                    pos = self.locate("new_mode", frame)
                    if not pos:
                        break
                if time.monotonic() >= deadline:
                    return
                log("Открываю «НОВИНКА!» в режимах")
                self.ctl.click(*pos)
                # Ждём исчезновения надписи, не нажимаем повторно по той же карте.
                for delay in (0.32, 0.3, 0.5):
                    time.sleep(delay)
                    frame = self._mode_frame()
                    if frame is None:
                        return
                    nxt = self.locate("new_mode", frame)
                    if not nxt or abs(nxt[0]-pos[0]) > 50 or abs(nxt[1]-pos[1]) > 50:
                        break
                else:
                    log("Карточка не открылась, возвращаюсь в лобби")
                    return
                pos = nxt
            if stopped or page + 1 == MODE_PAGES or time.monotonic() >= deadline or _end_of_modes(frame):
                return
            previous = _mode_strip(frame)
            self.ctl.drag(1100, 560, 680, 560, steps=20)
            time.sleep(0.5)
            frame = self._mode_frame()

    # --- приглашения ---

    def mute_invites(self):
        """Настройки -> Общение: заглушить приглашения в команду на 30 дней, блокировать предложения дружить."""
        log("Глушу приглашения в команду и в друзья (Настройки -> Общение)")
        if not self.home():
            return False
        self.ctl.click(*self.cfg["main_menu"])
        if not self.click_text("НАСТРОЙКИ", (1000, 70, 1280, 140), timeout=4):
            self.home()
            return False
        if not self.click_text("ОБЩЕНИЕ", (800, 240, 1100, 320), timeout=4):
            self.home()
            return False
        if not self.find_text("ОБЩЕНИЕ", (500, 60, 800, 120), timeout=3):
            self.home()
            return False
        ok = self._apply_mutes()
        if self._social_visible(self.win.grab()):
            self.ctl.click(1100, 90)
            time.sleep(0.4)
        self.home()
        return ok

    def _social_visible(self, frame):
        return frame is not None and self.win.is_foreground() and bool(self.social_title.find(frame))

    def _apply_mutes(self):
        changed = False
        points = self.cfg["mute_clicks"]
        for i, point in enumerate(points):
            self.ctl._check_gate()
            frame = self.win.grab()
            if not self._social_visible(frame):
                return False
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            if _invite_state(hsv, point, i == 2) is not False:
                continue
            self.ctl.click(*point)
            changed = True
            time.sleep(0.35)
        frame = self.win.grab()
        if not self._social_visible(frame):
            return False
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Отметку на 25 дней ставим только для полного срока.
        confirmed = all(_mute_state(hsv, p, i == 2) is True for i, p in enumerate(points))
        if changed:
            if not self.click_text("ПОДТВЕРДИТЬ", (840, 530, 1120, 630), timeout=2, wait=0.6):
                return False
        if not confirmed:
            log("Срок 30 дней или блокировка не подтверждены. Повторно не нажимаю")
        return confirmed


def _card_pos(index, frame):
    """Найти портрет по трём вертикальным линиям рамки, включая полосу силы справа."""
    if frame is None or not 0 <= index < 9:
        return None
    col, row = divmod(index, 3)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dark = np.array([(gray[y - 50:y + 45] < 55).mean(axis=0) for y in CARD_ROWS])
    # Расстояние между линиями с учётом масштабирования окна может отличаться на 4 пикселя.
    near = cv2.dilate(dark, np.ones((1, 9), np.uint8))
    portrait, strip = 233, 49
    score = np.minimum.reduce((dark[:, portrait:-strip], near[:, :-(portrait + strip)],
                               near[:, portrait + strip:]))
    start = col * 310
    column = score[:, start:start + 280]
    # У всех строк столбца общий правый край. После поиска может остаться одна строка.
    edge = int(column.sum(axis=0).argmax())
    if column[row, edge] < 0.72:
        return None
    return start + edge + portrait - portrait // 2, CARD_ROWS[row]


def _name_box(frame, pos):
    """Собрать буквы справа налево, отделив имя от светлых участков портрета."""
    x, y = pos
    right, baseline = x + 114, y + 64
    left = right - 196
    mask = _white(frame[baseline - 14:baseline + 14, left:right])
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    # Дефис в «8-БИТ» и «R-T» ниже букв, но соединяет обе части имени.
    parts = sorted((int(x), int(x + w)) for x, y, w, h, _ in stats
                   if (10 <= h <= 20 and 3 <= w <= 37) or
                   (2 <= h <= 5 and 6 <= w <= 13 and 11 <= y + h / 2 <= 17))
    start = right - left
    for a, b in reversed(parts):
        if start - b > 14:
            break
        start = a
    if start == right - left:
        return None
    return left + start - 1, baseline - 10, left + parts[-1][1] + 3, baseline + 12


def _grid_prestige(frame, pos):
    """Белая цифра в левой части полоски кубков. На обычном значке вместо цифры золотой кубок."""
    x, y = pos
    badge = frame[y + 66:y + 104, x - 124:x - 89]
    gold = cv2.inRange(cv2.cvtColor(badge, cv2.COLOR_BGR2HSV), (8, 120, 170), (35, 255, 255))
    if cv2.countNonZero(gold) > 100:
        return 0
    white = _white(badge)
    stats = cv2.connectedComponentsWithStats(white)[2][1:]
    for left, top, w, h, area in stats:
        if 12 <= h <= 20 and 5 <= w <= 15 and area >= 45 and 12 <= left + w / 2 <= 22:
            if w / h < 0.55:
                return 1
            digit = white[top:top + h, left:left + w]
            return 2 if (digit[int(h * 0.8):] > 0).mean() > 0.55 else 3
    return None


def _already_selected(frame):
    return any(ocr.normalize(line.text) in {"ВЫБРАН", "ВЫБРАНА", "ВЫБРАНО"}
               for line in ocr.read_white(frame, SELECT_LABEL, scale=2))


def _lobby_number(frame):
    """Отделить цифры кубков от блика на чаше слева и уровня силы справа."""
    x1, y1, x2, y2 = LOBBY_TROPHIES
    stats = cv2.connectedComponentsWithStats(_white(frame[y1:y2, x1:x2]))[2][1:]
    parts = sorted((int(x), int(w), int(h)) for x, y, w, h, area in stats
                   if 13 <= h <= 22 and 4 <= w <= 16 and 18 <= y + h / 2 <= 26
                   and area > w * h * 0.38 and x + x1 >= 572)
    if not parts or parts[0][0] + x1 >= 665:
        return None
    digits = []
    end = parts[0][0]
    for x, w, h in parts:
        if x - end > 6:
            break
        digits.append((w, h))
        end = x + w
    if len(digits) > 4:
        return None
    # Узкие единицы Windows OCR часто не распознаёт даже в строке из нескольких единиц.
    if all(w / h < 0.51 for w, h in digits) and len(digits) <= 3:
        return int("1" * len(digits))
    start = x1 + parts[0][0]
    crop = frame[y1 + 10:y2 - 10, start - 2:x1 + end + 2]
    single = len(digits) == 1
    if single:
        crop = cv2.hconcat([crop] * 3)
    votes = Counter()
    for scale in LOBBY_SCALES:
        lines = ocr.read_white(crop, (0, 0, crop.shape[1], crop.shape[0]), scale=scale)
        text = "".join(line.text for line in lines).replace(" ", "")
        if single:
            if not re.fullmatch(r"(\d)\1\1", text):
                continue
            text = text[0]
        if len(text) == len(digits) and text.isdecimal() and int(text) <= 1000:
            votes[int(text)] += 1
            if votes[int(text)] >= 2:
                return int(text)
    return None


def _white(img):
    """Маска белого текста: надписи на карточке бойца стоят на плашках разного цвета."""
    return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (0, 0, 200), (180, 70, 255))


def _name_fragment(found, want):
    # У имени с дефисом или пробелом OCR может захватить только последнее слово.
    # Это допускает просмотр карточки, но для выбора нужно полное имя на странице.
    return 3 <= len(found) < len(want) and want.endswith(found)


def _same_name(found, want):
    """Допуск для открытия страницы. Перед выбором нужна отдельная проверка имени."""
    a, b = ocr.normalize(found), ocr.normalize(want)
    if not a or not b:
        return False
    if min(len(a), len(b)) <= 2:
        return a == b
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 1


def paste(text):
    """Ввести текст (в том числе кириллицу) в поле BlueStacks через буфер обмена Windows."""
    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
    finally:
        win32clipboard.CloseClipboard()
    time.sleep(CLIPBOARD_SYNC)
    pydirectinput.keyDown("ctrl")
    pydirectinput.press("v")
    pydirectinput.keyUp("ctrl")


def _parse_quests(lines, frame):
    """Собрать карточки квестов из строк OCR: заголовок «ВЫИГРАЙ БОЙ 5 Р.», под ним «С БОЙЦОМ А, Б ИЛИ В».
    Строки одной карточки стоят друг под другом в одной колонке; ниже слева — полоска прогресса."""
    quests = []
    heads = [l for l in lines if re.match(r"(ВЫИГРА|ПОБЕД|СЫГРА|НАНЕС|СРАЗ|ИСЦЕЛ|ПОЛУЧ|СОБЕР)", ocr.normalize(l.text))]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    for head in heads:
        below = sorted((l for l in lines if l is not head and abs(l.x - head.x) < 130 and 0 < l.y - head.y < 75),
                       key=lambda l: l.y)
        text = " ".join([head.text] + [l.text for l in below if not re.fullmatch(r"[\d\s/О]+", l.text)])
        quest = Quest(text=re.sub(r"\s+", " ", text).upper(), progress=_progress(hsv, head))
        m = re.search(r"С\s*БО[ИЙ]Ц(?:ОМ|АМИ)\s+(.+)", quest.text)
        if m:
            parts = re.split(r",|\.\s*\.|\bИЛИ\b", m.group(1))  # OCR иногда читает запятую как точку
            quest.brawlers = [p.strip(" .") for p in parts if len(p.strip(" .")) >= 2]
        quests.append(quest)
    return quests


def _progress(hsv, head):
    """Доля заполнения полоски прогресса под заголовком квеста: пустая часть тёмно-синяя, заполненная светлая.
    Цифры «3/5» на полоске OCR читает ненадёжно, поэтому меряем цветом."""
    x1, x2 = max(head.x - 213, 0), max(head.x - 27, 0)
    for dy in range(60, 130, 2):
        y = head.y + dy + 8  # чуть ниже середины полоски, где нет цифр
        if y >= hsv.shape[0] or x2 - x1 < 50:
            return None
        row = hsv[y, x1:x2]
        empty = (row[:, 0] >= 108) & (row[:, 0] <= 118) & (row[:, 2] < 110) & (row[:, 2] > 40)
        filled = (row[:, 0] >= 95) & (row[:, 0] <= 110) & (row[:, 2] > 200) & (row[:, 1] < 160)
        if (empty | filled).mean() > 0.7:
            return filled.sum() / max((empty | filled).sum(), 1)
    return None


def doable(quest):
    """Квест с конкретными бойцами, который можно делать в Столкновении и который ещё не выполнен."""
    if not quest.brawlers or any(w in quest.text for w in QUEST_SKIP):
        return False
    if "В РЕЖИМЕ" in quest.text and "СТОЛКНОВ" not in quest.text:
        return False
    return quest.progress is None or quest.progress < 0.98
