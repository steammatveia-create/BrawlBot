"""Что видно на поле боя: свой боец и его здоровье, враги и ящики.
Свой боец — под своим ником (зелёный текст ищем шаблоном), ниже ника полоска здоровья: зелёная при полном
здоровье, жёлтая на середине, красная почти на нуле. У разных команд противника разные цвета полосок."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .log import log
from .vision import Template, in_ranges, load_image, save_image

# Элементы интерфейса, где бывает красный и зелёный (кнопки, лента убийств, чат): [x1, y1, x2, y2]
HUD_ZONES = [(0, 0, 1280, 95), (0, 0, 330, 175), (0, 480, 260, 720), (900, 440, 1280, 720), (1130, 300, 1240, 400)]
DIGIT_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))  # соединить цифры одного числа
SAME_BAR = 30  # расстояние между обрывками одного числа
# Своя полоска здоровья относительно центра ника (кадр 1280x720): начало окна чуть левее края полоски
# и нижние строки, которые не закрыты цифрами здоровья
BAR_LEFT, BAR_PAD, BAR_ROWS = -38, 3, (24, 31)
AMMO_ROWS, AMMO_SEGMENT = (36, 43), 22  # ряд патронов под полоской здоровья и ширина одного деления
OWN_ZONE = (-50, -25, 50, 50)  # ник, полоска здоровья и патроны — здесь красное не враг
ENEMY_BAR_FULL = 64  # полная полоска противника или союзника, залита слева
CUBE_HSV = ((50, 112, 160), (64, 165, 255))  # цвет куба силы
BOLT_HSV = ((18, 90, 170), (38, 255, 255))   # жёлтая молния на кубе: у клубов газа того же цвета её нет
BOLT_MIN = 5                                 # столько её пикселей должно быть внутри пятна
# Обычно боец стоит у центра экрана (640, 368). Ушёл от него дальше этих границ — камера упёрлась в край карты
CLAMP_TOP, CLAMP_BOTTOM, CLAMP_LEFT, CLAMP_RIGHT = 320, 420, 590, 690
MAP_TOP, MAP_BOTTOM = 145, 530   # где тогда на экране верхний и нижний край карты
MAP_LEFT, MAP_RIGHT = (135, -0.111), (1145, 0.125)  # боковые края наклонены из-за перспективы: x = начало + наклон * y
# Маркер союзника за экраном: капля с портретом у края экрана. Цвет как у полоски здоровья: зелёный, жёлтый, красный.
# Оранжевое и красное не берём: того же цвета кольца под врагами, конусы и лента убийств
MARKER_HSV = ((22, 200, 200), (66, 255, 255))
MARKER_FULL = 31        # зеленее этого — союзник здоров, такие бывают только у настоящих капель, а не у колец вокруг ящиков
MARKER_EDGE = 85        # центр капли не дальше этого от края экрана
MARKER_SIDE = (25, 115)  # ширина и высота капли
MARKER_AREA = 200       # сколько в ней закрашено (середину закрывает портрет)
MARKER_HULL = 700       # и какая площадь у её контура: пятна и значки меньше
MARKER_NOT = [(1080, 650, 55), (980, 570, 55), (1130, 510, 95)]  # кнопки того же цвета: x, y, радиус
MARKER_FEED = (0, 105, 70, 160)  # значок черепа в ленте убийств — того же цвета, что жёлтая капля
# «Оба товарища по команде пали!» — красная надпись на всю строку («Товарищ по команде пал!» жёлтая)
DOWN_REGION = (356, 80, 922, 112)


@dataclass
class View:
    me: tuple = None    # где свой боец (x, y) в кадре 1280x720, None — не нашли
    hp: float = None    # доля здоровья 0..1, None — не разглядели
    ammo: int = None    # сколько заряженных патронов, None — не разглядели
    enemies: list = field(default_factory=list)  # [(x, y, доля здоровья)] — вражеские бойцы
    boxes: list = field(default_factory=list)    # [(x, y)] — ящики с кубами силы
    mates: list = field(default_factory=list)    # [(x, y)] — союзники по команде
    markers: list = field(default_factory=list)  # [(x, y, тон капли)] — союзники за экраном: идти в сторону капли
    mates_down: bool = False  # надпись «Оба товарища по команде пали!»
    cubes: list = field(default_factory=list)    # [(x, y)] — кубы силы на земле
    lag: bool = False   # на экране знак плохой связи: картинка может стоять, хотя боец идёт
    respawn: bool = False  # надпись «Возвращение через»: боец погиб и ждёт возвращения
    ready: set = field(default_factory=set)  # доступные на экране способности
    idle: bool = False  # игра предупреждает о неактивности: надо двигаться, иначе отключит от боя


def off_map(shape, me, scale=1):
    """Маска того, что за картой (декорации вокруг неё). У края карты камера упирается, и боец уходит от центра экрана,
    а граница карты стоит на постоянном месте экрана. shape и scale — размер маски и во сколько раз она меньше кадра."""
    mask = np.zeros(shape, bool)
    if CLAMP_TOP <= me[1] <= CLAMP_BOTTOM and CLAMP_LEFT <= me[0] <= CLAMP_RIGHT:
        return mask
    ys = np.arange(shape[0])[:, None] * scale
    xs = np.arange(shape[1])[None, :] * scale
    if me[1] < CLAMP_TOP:
        mask |= ys < MAP_TOP
    if me[1] > CLAMP_BOTTOM:
        mask |= ys > MAP_BOTTOM
    if me[0] < CLAMP_LEFT:
        mask |= xs < MAP_LEFT[0] + MAP_LEFT[1] * ys
    if me[0] > CLAMP_RIGHT:
        mask |= xs > MAP_RIGHT[0] + MAP_RIGHT[1] * ys
    return mask


def nearest(points, origin):
    """Ближайшая точка и расстояние до неё, или (None, inf)."""
    if not points:
        return None, float("inf")
    dist = [np.hypot(p[0] - origin[0], p[1] - origin[1]) for p in points]
    i = int(np.argmin(dist))
    return points[i], dist[i]


def _green(hsv):
    """Маска ярко-зелёного текста своего ника."""
    return cv2.inRange(hsv, (58, 170, 140), (78, 255, 255))


def _fill_from_left(filled, max_gap=2):
    """Сколько столбцов залито сплошь от левого края полоски. Разрыв больше max_gap — дальше уже не полоска,
    а что-то поверх неё (например, значок кубов врага, который стоит вплотную)."""
    start = next((i for i in range(min(8, len(filled))) if filled[i]), None)
    if start is None:
        return 0
    end = gap = 0
    for i in range(start, len(filled)):
        if filled[i]:
            end, gap = i + 1, 0
        else:
            gap += 1
            if gap > max_gap:
                break
    return end


def _own_health(bar, full, s, v):
    health = cv2.inRange(bar, (0, s, v), (80, 255, 255)) | cv2.inRange(bar, (165, s, v), (180, 255, 255))
    fill = _fill_from_left(health.any(axis=0))
    if not fill:
        return None
    if fill < full * 0.8:
        # Голубая шкала/ник союзника может закрывать середину зелёной полосы.
        # При перекрытии сохраняем последнее надёжное значение в Combat.
        cyan = cv2.inRange(bar, (81, 70, 140), (105, 255, 255))
        green = cv2.inRange(bar[:, fill:], (39, 90, 120), (78, 255, 255))
        if cv2.countNonZero(cyan) >= 10 or cv2.countNonZero(green) >= 45:
            return None
    return min(max(fill - BAR_PAD, 0) / full, 1.0)


def _ammo_count(ammo):
    """Ноль только при видимой пустой шкале. У отдельных бойцов здесь своя шкала."""
    ready = cv2.inRange(ammo, (5, 150, 170), (16, 255, 255))
    cols = int((np.count_nonzero(ready, axis=0) >= 2).sum())
    if cols >= 5:
        return min(3, int(cols / AMMO_SEGMENT + 0.15))
    empty = cv2.inRange(ammo, (102, 45, 45), (125, 144, 120))
    if (np.count_nonzero(empty, axis=0) >= 3).sum() >= 2 * AMMO_SEGMENT:
        return 0
    return None


def _own_from_bar(hsv):
    """Цифры урона закрыли ник. У своего бойца под числом ХП более широкая шкала.
    Пробуем только рядом с центром камеры и только если видны обе части шкалы."""
    white = cv2.inRange(hsv[220:340, 510:770], (0, 0, 185), (180, 85, 255))
    joined = cv2.morphologyEx(white, cv2.MORPH_CLOSE, DIGIT_CLOSE)
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    for x, y, w, h, area in stats[1:].tolist():
        if not (6 <= h <= 18 and 15 <= w <= 48 and area >= 0.47 * w * h):
            continue
        cx, bottom = 510 + x + w // 2, 220 + y + h
        if not (550 <= cx <= 730 and 240 <= bottom <= 330):
            continue
        bar = hsv[bottom + 3:bottom + 9, cx - 35:cx + 35]
        hue, sat, val = cv2.split(bar)
        fill = ((hue <= 32) | ((45 <= hue) & (hue <= 59))) & (sat > 120) & (val > 140)
        dark = cv2.inRange(bar, (116, 100, 75), (130, 160, 120)) > 0
        filled = np.count_nonzero(fill.sum(axis=0) >= 3)
        empty = np.count_nonzero(dark.sum(axis=0) >= 3)
        if filled >= 3 and empty >= 4 and filled + empty >= 65:
            return cx, bottom - 23  # центр ника относительно нижнего края числа ХП
    return None


def _health_bars(hsv, detailed=False):
    """Цифры центрированы даже при пустой полоске. Проверяем заливку сразу под ними.
    Прозрачные кнопки закрывают часть поля, но под ними часто видны и цифры, и полоска."""
    white = cv2.inRange(hsv, (0, 0, 213), (180, 74, 255))
    # Лента выбывших бывает с обеих сторон. Под ней длинная чёрная черта.
    for left in (0, hsv.shape[1] - 285):
        band = hsv[150:170, left:left + 285, 2]
        if np.any((band < 32).sum(axis=1) > 210):
            white[75:170, left:left + 285] = 0
    joined = cv2.morphologyEx(white, cv2.MORPH_CLOSE, DIGIT_CLOSE)
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    half = ENEMY_BAR_FULL // 2
    for x, y, w, h, area in stats[1:].tolist():
        if not (6 <= h <= 18 and 15 <= w <= 56 and area >= 0.47 * w * h):
            continue
        cx, bottom = x + w // 2, y + h
        if cx < 24 or cx >= hsv.shape[1] - 24 or bottom + 4 >= hsv.shape[0]:
            continue
        # У цифр здоровья есть тёмный контур. Белый рис над оранжевой
        # стеной на «Лесных лилиях» проходит проверку цвета, но без контура.
        roi = np.s_[max(0, y - 3):bottom + 3, max(0, x - 3):x + w + 3]
        digits = white[roi]
        outline = cv2.dilate(digits, np.ones((7, 7), np.uint8)) > digits
        weak_outline = np.count_nonzero((hsv[roi][:, :, 2] < 116) & outline) < 0.30 * outline.sum()
        bar = hsv[bottom:bottom + 7, max(cx - half, 0):cx + half]
        hue, sat, val = cv2.split(bar)
        ally = (86 <= hue) & (hue <= 98) & (sat >= 154) & (val >= 210)
        # Сразу после попадания голубая полоска на миг белеет. Проверяем также голубой ник.
        if bottom >= 25 and np.count_nonzero((86 <= hue) & (hue <= 98) & (val >= 230)) > 150:
            name = hsv[bottom - 25:bottom - 11, max(cx - 30, 0):cx + 30]
            if cv2.countNonZero(cv2.inRange(name, (85, 65, 160), (100, 255, 255))) > 60:
                ally |= (86 <= hue) & (hue <= 98) & (sat >= 20) & (val >= 225)
        enemy = ((hue <= 30) | (hue >= 170)) & (sat >= 96) & (val >= 168)
        if w > 48 and np.count_nonzero(enemy & (sat >= 165)) < 85:
            continue
        for friendly, mask in ((True, ally), (False, enemy)):
            cols = np.flatnonzero(mask.sum(axis=0) >= 2)
            if len(cols) < 5 or cols[0] > 13 or len(cols) * 2 < cols[-1] + 1:
                continue  # отдельные блики, цвет только справа или слишком много дыр
            if not friendly and weak_outline:
                # У верхнего края обводка цифр обрезана. Ищем нижнюю рамку шкалы.
                edge = hsv[bottom + 4:bottom + 11, max(0, cx - 26):cx + 26, 2]
                if not np.any((edge < 120).sum(axis=1) >= 26):
                    continue
            end = int(cols[-1]) + 1
            if end < half:
                # У короткой полоски правая часть тёмная. Рядом с цифрами бывают цветные значки.
                tail = bar[:, half + 5:half + 30]
                if (cv2.inRange(tail, (103, 40, 40), (139, 180, 180)) > 0).mean() < 0.35:
                    continue
            result = cx, bottom - 3, friendly, end / ENEMY_BAR_FULL
            yield (*result, w) if detailed else result
            break


def _super_ready(hsv):
    # Без гаджета и с гаджетом кнопка отличается размером и положением.
    # Внешняя жёлтая дуга показывает неполный заряд. Смотрим внутри неё:
    # золотая заливка вокруг белого черепа сохраняется и при вспышке.
    for x, y, radius in ((1040, 602, 30), (978, 572, 38)):
        tile = hsv[y-radius:y+radius, x-radius:x+radius]
        gold = cv2.inRange(tile, (8, 110, 135), (39, 255, 255))
        if cv2.countNonZero(gold) < 0.24 * gold.size:
            continue
        yy, xx = np.ogrid[-radius:radius, -radius:radius]
        r2 = xx**2 + yy**2
        ring = (r2 > (radius * 0.58)**2) & (r2 < (radius * 0.77)**2)
        white = cv2.inRange(tile, (0, 0, 180), (180, 105, 255))
        if (gold[ring] > 0).mean() >= 0.40 and (white[r2 < (radius * 0.49)**2] > 0).mean() >= 0.20:
            return True
    return False


def _ready_skills(hsv):
    # Стандартный интерфейс 1280x720. Проверяем цвет кнопки и тёмный
    # ободок, чтобы не принять за неё одноцветную часть карты.
    ready = {"super"} if _super_ready(hsv) else set()
    for key, x, y, radius, lo, hi in (
        ("gadget", 1101, 657, 26, 42, 87),
        ("hypercharge", 964, 665, 26, 128, 169),
    ):
        tile = hsv[y-radius:y+radius, x-radius:x+radius]
        color = cv2.inRange(tile, (lo, 125, 145), (hi, 255, 255))
        if cv2.countNonZero(color) < 0.23 * color.size:
            continue
        yy, xx = np.ogrid[-radius:radius, -radius:radius]
        rim = (xx**2 + yy**2 >= (radius - 6)**2) & (xx**2 + yy**2 <= radius**2)
        if (tile[:, :, 2][rim] < 105).mean() > 0.3:
            ready.add(key)
    return ready


class Sight:
    def __init__(self, cfg, root):
        self.cfg = cfg
        self.name_path = root / cfg["own_name_template"]
        self.enemy_offset = cfg["enemy_body_offset"]
        self.name = None
        if self.name_path.exists():
            self.name = _green(cv2.cvtColor(load_image(self.name_path), cv2.COLOR_BGR2HSV))
        self.last = None    # где ник был в прошлый раз: сначала ищем рядом, это в разы быстрее
        self.misses = 0     # сколько кадров подряд ник не нашёлся шаблоном
        self.learned = {}   # кандидаты в шаблон ника: позиция -> сколько раз видели
        self.cube_hsv = [CUBE_HSV]  # цвета куба силы: свой и те, что показал человек
        icon = cfg["lag_icon"]
        self.lag_icon = Template(root / icon["template"], icon["threshold"], icon["region"], prefilter=True)
        text = cfg["respawn"]
        self.respawn_text = Template(root / text["template"], text["threshold"], text["region"], scales=(1.12,), prefilter=True)
        text = cfg["idle_warning"]
        self.idle_text = Template(root / text["template"], text["threshold"], text["region"], prefilter=True)

    def use_name(self, path):
        """Свой ник над бойцом у каждого аккаунта свой. Шаблона ещё нет — бот найдёт ник сам и сохранит его сюда."""
        self.name_path = path
        self.name = _green(cv2.cvtColor(load_image(path), cv2.COLOR_BGR2HSV)) if path.exists() else None
        self.last, self.misses, self.learned = None, 0, {}

    def _learn_name(self, hsv, green):
        """Шаблона ника нет или он от другого аккаунта: найти свой ник без шаблона — ярко-зелёная надпись,
        под которой полоска здоровья, — и, увидев её несколько раз подряд, сохранить как новый шаблон."""
        mask = cv2.dilate(green, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, w, h, _ in stats[1:]:
            if not (25 <= w <= 170 and 10 <= h <= 28):
                continue
            cx, cy = x + w // 2, y + h // 2
            bar = hsv[cy + BAR_ROWS[0]:cy + BAR_ROWS[1], max(cx - 35, 0):cx + 35]
            if not bar.size or (cv2.inRange(bar, (0, 140, 140), (80, 255, 255)) > 0).mean() < 0.3:
                continue
            key = (cx // 40, cy // 40)
            self.learned[key] = self.learned.get(key, 0) + 1
            if self.learned[key] >= 5:
                self.name = green[y:y + h, x:x + w].copy()
                if self.name_path is not None:
                    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                    save_image(self.name_path, frame[y:y + h, x:x + w])
                    log(f"Нашёл свой ник и сохранил шаблон {self.name_path.name}")
                self.learned.clear()
            return cx, cy
        return None

    def _match(self, green, x0=0, y0=0):
        res = cv2.matchTemplate(green, self.name, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score < self.cfg["name_threshold"]:
            return None
        h, w = self.name.shape
        return x0 + x + w // 2, y0 + y + h // 2

    def _find_name(self, green, hsv):
        """Центр своего ника или None."""
        if self.name is None or self.misses > 300:  # шаблона нет или ник давно не находится
            pos = self._learn_name(hsv, green)
            if pos and self.name is not None:
                self.misses = 0
            return pos
        pos = self._find_by_template(green)
        self.misses = 0 if pos else self.misses + 1
        return pos

    def _find_by_template(self, green):
        if self.last:
            x0, y0 = max(self.last[0] - 140, 0), max(self.last[1] - 90, 0)
            near = green[y0:self.last[1] + 90, x0:self.last[0] + 140]
            if near.shape[0] > self.name.shape[0] and near.shape[1] > self.name.shape[1]:
                pos = self._match(near, x0, y0)
                if pos:
                    self.last = pos
                    return pos
        # Положительное совпадение обязательно перекрывает хотя бы один зелёный
        # пиксель. По краям оставляем запас на полную ширину и высоту ника.
        x, y, w, h = cv2.boundingRect(green)
        self.last = None
        if w and h:
            th, tw = self.name.shape
            left, top = max(0, x - tw + 1), max(0, y - th + 1)
            search = green[top:y + h + th - 1, left:x + w + tw - 1]
            if search.shape[0] >= th and search.shape[1] >= tw:
                self.last = self._match(search, left, top)
        return self.last

    @staticmethod
    def _caption(template, frame, hsv):
        # У обоих белых заголовков больше 3000 светлых пикселей.
        if template.region:
            x, y, w, h = template.region
            if cv2.countNonZero(cv2.inRange(hsv[y:h, x:w], (0, 0, 160), (180, 95, 255))) < 480:
                template.score = 0.0
                return False
        return bool(template.find(frame))

    def look(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        view = View(ready=_ready_skills(hsv), respawn=self._caption(self.respawn_text, frame, hsv),
                    idle=self._caption(self.idle_text, frame, hsv),
                    markers=self._markers(hsv), mates_down=self._mates_down(hsv))
        s, v = self.cfg["min_sat"], self.cfg["min_val"]  # полоски яркие и насыщенные
        icon = self.lag_icon.find(frame)
        if icon:  # знак плохой связи — не враг и не куб: его как будто нет
            h, w = self.lag_icon.img.shape[:2]
            hsv[max(icon[1] - h // 2 - 5, 0):icon[1] + h // 2 + 5, max(icon[0] - w // 2 - 5, 0):icon[0] + w // 2 + 5] = 0
            view.lag = True

        green = _green(hsv)
        for x1, y1, x2, y2 in HUD_ZONES:
            green[y1:y2, x1:x2] = 0
        own = self._find_name(green, hsv)
        if own is None and not view.respawn:
            own = _own_from_bar(hsv)  # по запасному признаку шаблон ника не переучиваем
        if own:
            view.me = (own[0], own[1] + self.cfg["own_body_offset"])
            full = self.cfg["own_bar_width"]
            left = max(own[0] + BAR_LEFT, 0)
            bar = hsv[own[1] + BAR_ROWS[0]:own[1] + BAR_ROWS[1], left:left + full + BAR_PAD + 5]
            if bar.size:
                view.hp = _own_health(bar, full, s, v)
                if view.hp is None:
                    # Значок щита закрывает левый край, цифры — верх шкалы.
                    lower = hsv[own[1]+28:own[1]+34, left:left+full+BAR_PAD]
                    if lower.size:
                        green_bar = cv2.inRange(lower, (41, 125, 150), (78, 255, 255))
                        if np.count_nonzero(green_bar.any(axis=0)) >= .83 * full:
                            view.hp = 1.
            # патроны: под полоской здоровья ряд из 3 делений, заряженные — оранжевые
            ammo = hsv[own[1] + AMMO_ROWS[0]:own[1] + AMMO_ROWS[1], left:left + full + BAR_PAD + 5]
            if ammo.size:
                view.ammo = _ammo_count(ammo)

        for cx, y, friendly, hp, width in _health_bars(hsv, detailed=True):
            cy = y + (self.cfg["enemy_body_offset"] if friendly else self.enemy_offset)
            if not friendly and width >= 38 and y + 166 < hsv.shape[0]:
                # У большого робота основание примерно на 60 пикселей ниже обычного.
                ring = hsv[y+131:y+166, max(0, cx-55):cx+55]
                if cv2.countNonZero(cv2.inRange(ring, (0, 100, 175), (7, 255, 255))) >= 650:
                    cy += 60
            if own and OWN_ZONE[0] <= cx - own[0] <= OWN_ZONE[2] and OWN_ZONE[1] <= y - own[1] <= OWN_ZONE[3]:
                continue  # свои патроны или своя полоска здоровья, когда она красная
            if any(np.hypot(cx - p[0], cy - p[1]) < SAME_BAR for p in view.enemies + view.boxes + view.mates):
                continue
            if friendly:
                view.mates.append((cx, cy))
            elif self._is_box(hsv, cx, y):
                view.boxes.append((cx, cy))
            else:
                view.enemies.append((cx, cy, hp))

        view.cubes = self._cubes(hsv, own)
        return view

    @staticmethod
    def _markers(hsv):
        """Союзники за экраном: у края экрана насыщенная капля вокруг портрета, в её сторону и надо идти."""
        mask = cv2.inRange(hsv, *MARKER_HSV)
        h, w = mask.shape
        mask[MARKER_EDGE + 25:h - MARKER_EDGE - 25, MARKER_EDGE + 25:w - MARKER_EDGE - 25] = 0
        for x, y, r in MARKER_NOT:
            cv2.circle(mask, (x, y), r, 0, -1)
        hue = hsv[:, :, 0]
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            cx, cy = x + bw // 2, y + bh // 2
            if not (MARKER_SIDE[0] <= bw <= MARKER_SIDE[1] and MARKER_SIDE[0] <= bh <= MARKER_SIDE[1]) \
                    or min(cx, cy, w - cx, h - cy) > MARKER_EDGE or cv2.contourArea(cv2.convexHull(c)) < MARKER_HULL:
                continue
            painted = mask[y:y + bh, x:x + bw] > 0
            tone = int(np.median(hue[y:y + bh, x:x + bw][painted])) if painted.any() else 0
            in_feed = MARKER_FEED[0] <= cx <= MARKER_FEED[2] and MARKER_FEED[1] <= cy <= MARKER_FEED[3]
            if painted.sum() >= MARKER_AREA and not (in_feed and tone < MARKER_FULL):
                found.append((cx, cy, tone))
        return found

    @staticmethod
    def _mates_down(hsv):
        """Красная надпись на всю строку: столбцов с красным больше половины, а в полоске здоровья врага их мало."""
        x1, y1, x2, y2 = DOWN_REGION
        band = hsv[y1:y2, x1:x2]
        red = cv2.inRange(band, (0, 170, 170), (8, 255, 255)) | cv2.inRange(band, (174, 170, 170), (180, 255, 255))
        # Длинная надпись пересекает центр, в отличие от стен по краям.
        columns = (red > 0).any(axis=0)
        return columns.mean() >= 0.5 and columns[200:365].mean() >= 0.4 and (band[:, :, 2] < 80).mean() > 0.1

    def _cubes(self, hsv, own):
        """Кубы силы («банки») на земле: сплошные ярко-салатовые пятна размером с куб и с жёлтой молнией внутри.
        Похожий цвет у газа (он сплошной и большой, а молнии в его клубах нет), у своего кольца под ногами (оно полое) и ника — их отсекаем."""
        mask = in_ranges(hsv, self.cube_hsv)
        if own:  # свой ник, полоска здоровья и зелёное кольцо под бойцом
            x, y = own[0], own[1] + 108
            mask[max(y - 130, 0):y + 60, max(x - 90, 0):x + 90] = 0
            mask[off_map(mask.shape, (own[0], own[1] + self.cfg["own_body_offset"]))] = 0
        mask[:, :60] = 0
        mask[:, -60:] = 0
        mask[-60:, :] = 0  # значки союзников за краем экрана
        mask[:95, :] = 0
        mask[:175, :330] = 0
        mask[:175, -285:] = 0
        for x, y, r in ((980, 570, 48), (1080, 655, 60), (1180, 350, 48), (890, 645, 57)):
            cv2.circle(mask, (x, y), r, 0, -1)
        # Убрать тонкие перемычки света между соседними кубами до склейки фрагментов.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if cv2.countNonZero(mask) < 120:
            return []
        _, _, stats, cent = cv2.connectedComponentsWithStats(mask)
        found = []
        for (x, y, w, h, area), (cx, cy) in zip(stats[1:], cent[1:]):
            if not (12 <= w <= 70 and 12 <= h <= 70 and 120 <= area <= 2500) or area / (w * h) < 0.45:
                continue
            cx, cy = int(cx), int(cy)
            cloud = cv2.inRange(hsv[cy - 60:cy + 60, cx - 60:cx + 60], (45, 70, 150), (65, 140, 255)).mean() / 255
            if cloud > 0.35:
                continue
            if cv2.countNonZero(cv2.inRange(hsv[y:y + h, x:x + w], *BOLT_HSV)) < BOLT_MIN:
                # В кусте иногда виден только край куба. Рядом с газом молнию снаружи не учитываем.
                edge = hsv[y - 7:y + h + 7, x - 7:x + w + 7]
                if cloud > 0.12 or cv2.countNonZero(cv2.inRange(edge, *BOLT_HSV)) < max(24, area * 0.12):
                    continue
            found.append((cx, cy))
        return found

    @staticmethod
    def _is_box(hsv, cx, y):
        """У ящика нет цветного ника. При ударе сундук меняет цвет, но остаётся жёлтое кольцо."""
        if y < 22 or y + 25 >= hsv.shape[0]:
            return False
        left = max(0, cx - 46)
        patch = hsv[y - 22:y + 89, left:cx + 46]
        x = cx - left
        name = patch[:14, max(0, x - 30):x + 30]
        text = cv2.inRange(name, (0, 80, 152), (28, 255, 255)) | cv2.inRange(name, (168, 80, 152), (180, 255, 255))
        if (text > 0).mean() >= 0.05:
            return False
        chest = patch[47:85, x - 23:x + 23]
        orange = cv2.inRange(chest, (5, 100, 145), (20, 255, 255))
        ring = patch[63:]
        return (orange > 0).mean() >= 0.18 or (ring.size > 0 and
                (cv2.inRange(ring, (20, 140, 130), (33, 255, 255)) > 0).mean() >= 0.15)
