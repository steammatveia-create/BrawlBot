"""Настоящая раскладка карты: какая сейчас карта и где на ней камера. Таблицы самой игры знают каждую клетку,
поэтому стены, кусты и вода известны и за экраном. Разметка не нужна, новая палитра не мешает.
Как ищем камеру: на верной карте и в верном месте цвет кадра почти целиком объясняется классом клетки (стена, куст,
вода, пол), какой бы ни была палитра. Этой долей (R²) сравниваются и места на карте, и сами карты. Всё считается на кадре,
выпрямленном из перспективы (сдвиг камеры там просто сдвиг), через преобразование Фурье: одна раскладка — несколько мс.
Если карта не определилась, Locator.fix — None, и бой видит стены и кусты по цвету, как раньше.
Раскладки лежат в maps.json.gz, их собирает tools/make_maps.py."""
import difflib
import gzip
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import ocr
from .log import log
from .path import Router

DATA = Path(__file__).with_name("maps.json.gz")
SIZE = 60
FREE, WALL, BUSH, WATER, BOX = 0, 1, 2, 3, 4   # что в клетке
CODES = np.zeros(256, np.uint8)
CODES[[ord("#"), ord("F"), ord("W"), ord("X")]] = WALL, BUSH, WATER, BOX  # как клетки записаны в maps.json.gz, остальное пол
SCALE = 4             # кадр приходит уменьшенным в 4 раза (как в бою)
X0, Y0 = 640.0, 374.0  # куда на кадре 1280x720 попадает точка под камерой
# Перспектива: x = X0 + FX * dx * s, y = Y0 + FY * dy * s, s = 1 / (1 - TILT * dy), где dx, dy — клетки от камеры.
# Это плоскость верхушек стен: их на кадре видно лучше всего. Подобрано по снимкам трёх карт с разной высотой блоков
FX, FY, TILT = 51.0, 41.25, 0.0105
DROP = 33.0           # на сколько пикселей основание стены ниже её верхушки: на этой же земле стоит и боец (проверено: с севера и юга он подходит к стенам одинаково)
SEARCH_PX, TRACK_PX = 4, 8            # пикселей выпрямленного кадра на клетку: при поиске и при отслеживании
SPAN_X, SPAN_Y = (-14, 14), (-10, 8)  # какую часть карты вокруг камеры видно: клетки по x и y
CAM_X, CAM_Y = (8.0, 52.0), (3.0, 60.0)  # где бывает камера: у края карты она упирается
MIN_COVER = 0.6       # столько видимого должно попасть на карту
# Круги интерфейса в кадре 1280x720 (x, y, радиус): джойстик, атака, супер, гаджет, чат
HUD_CIRCLES = [(130, 590, 110), (1130, 510, 95), (980, 570, 50), (1080, 650, 55), (1180, 350, 45)]
HUD_RECTS = [(0, 0, 400, 75), (0, 75, 290, 175), (356, 80, 922, 112)]  # «Осталось команд», лента убийств, «Товарищ пал»
BRIGHT_L = 235        # белое — надписи и вспышки, а не карта
SEARCH_MIN = 0.12     # R² меньше — карта тут ни при чём
SEARCH_LAST = 0.2     # столько нужно карте прошлого боя: её могли сменить, а в лобби бот на этот раз не заходил
MARGIN = 1.15         # лучшая карта должна быть во столько раз лучше следующей, если та здесь выглядит иначе
SAME_HERE = 0.05      # раскладки различаются здесь меньше чем на такую долю клеток — это почти одна и та же карта
CONFIRM = 2           # столько кругов подряд карта должна быть лучшей и камера не должна прыгать
CAM_SPEED = 7.0       # быстрее этого (клеток в секунду) камера не ездит: боец плюс рывок
CAM_SLACK = 2.0       # и столько клеток на погрешность
QUICK_ROUNDS = 10     # столько кругов пробовать только подсказку, потом все карты режима
ROUND_GAP = 0.15      # между кругами из одной-двух раскладок: иначе это почти один и тот же кадр
TRACK_EVERY = 0.2     # отслеживать камеру раз в столько секунд
TRACK_RADIUS = 2.5    # искать её вокруг прошлого места на столько клеток
TRACK_MIN = 0.1       # R² меньше — кадр плохой (газ, вспышка): камеру не двигаем
TRACK_SHARE = 0.4     # и если меньше такой доли от обычного для этой карты
STALE_AFTER = 1.0     # столько секунд без хорошего кадра — раскладке не верим, бой видит по цвету
LOST_AFTER = 3.0      # столько — ищем камеру заново
WRONG_LOSSES = 3      # столько раз подряд потеряли камеру — значит, карта не та
VARIANT_EVERY = 1.0   # раз в столько секунд сравнивать с другими раскладками той же карты: одно имя бывает у нескольких
VARIANT_GAIN = 0.3    # накопленный перевес в R², после которого верим другой раскладке (там, где они одинаковые, он не копится)
SURE_AFTER = 8.0      # столько секунд камера держится — значит, карта та: в бою она не меняется
SURE_SCORE = 0.2      # если R² при этом не меньше этого
WALL_WINDOW = 15      # на стольких последних кадрах смотрим, где стоит боец
WALL_HITS = 5         # столько раз «внутри стены» или в воде: на снимках это 1 кадр из 300, значит, карта или место не те
SLOW_ROUNDS = 4       # столько кругов по всем картам ничего не нашли: карты, видимо, нет в таблицах, искать реже
SLOW_EVERY = 0.15     # и пробовать одну раскладку раз в столько секунд, чтобы не тормозить бой
BROKEN_VOTES = 5      # столько раз подряд клетка выглядит как пол — стену или куст сломали
BROKEN_NEAR = 0.35    # клетка как пол: до пола меньше этой доли расстояния от пола до стен или кустов этой карты
BROKEN_BACK = 0.7     # а снова такая, как была: до пола больше этой доли
BROKEN_CONTRAST = 18  # стены или кусты должны отличаться от пола хотя бы так, иначе не понять
CELL_SEEN = 0.8       # столько клетки должно быть видно, чтобы судить о ней
BOX_SEEN = 25         # ящик виден, если клетка цветом отличается от пола хотя бы так (в одном имени бывают раскладки с разными ящиками)
DEPTH_PX = 4          # на сколько частей делить клетку, когда считаем глубину куста
LINE_STEP = 0.2       # с каким шагом смотреть прямую выстрела (клетки)
LINE_SKIP = 0.5       # сколько клеток у её концов не считать
LINE_HITS = 3         # столько точек в стене — выстрел в стену
MIN_CELLS = 4         # столько клеток вида должно быть на экране, чтобы знать его цвет


def to_screen(gx, gy, cam):
    """Точка на земле карты (клетки) -> кадр 1280x720."""
    dx, dy = gx - cam[0], gy - cam[1]
    s = 1 / (1 - TILT * dy)
    return X0 + FX * dx * s, Y0 + FY * dy * s + DROP


def to_cell(x, y, cam):
    """Точка на земле кадра 1280x720 -> клетки карты (дробные)."""
    v = (y - DROP - Y0) / FY
    dy = v / (1 + TILT * v)
    s = 1 / (1 - TILT * dy)
    return cam[0] + (x - X0) / (FX * s), cam[1] + dy


def ground_matrix(cam, scale):
    """Карта (клетки) -> земля кадра, уменьшенного в scale раз, для cv2.warpPerspective."""
    y0, w = Y0 + DROP, 1 + TILT * cam[1]
    return np.diag([1 / scale, 1 / scale, 1.0]) @ np.array([[FX, -TILT * X0, X0 * w - FX * cam[0]],
                                                            [0.0, FY - TILT * y0, y0 * w - FY * cam[1]],
                                                            [0.0, -TILT, w]])


def _table(px):
    """Выпрямленный кадр: откуда брать каждый его пиксель на кадре, уменьшенном в SCALE раз."""
    xs = (np.arange((SPAN_X[1] - SPAN_X[0]) * px) + 0.5) / px + SPAN_X[0]
    ys = (np.arange((SPAN_Y[1] - SPAN_Y[0]) * px) + 0.5) / px + SPAN_Y[0]
    u, v = np.meshgrid(xs, ys)
    s = 1 / (1 - TILT * v)
    return np.float32((X0 + FX * u * s) / SCALE - 0.5), np.float32((Y0 + FY * v * s) / SCALE - 0.5)


def _hud():
    """Что закрыто интерфейсом, кадр уменьшен в SCALE раз: 255 — видно."""
    mask = np.full((720 // SCALE, 1280 // SCALE), 255, np.uint8)
    for x, y, r in HUD_CIRCLES:
        cv2.circle(mask, (x // SCALE, y // SCALE), r // SCALE, 0, -1)
    for x1, y1, x2, y2 in HUD_RECTS:
        mask[y1 // SCALE:y2 // SCALE, x1 // SCALE:x2 // SCALE] = 0
    return mask


HUD = _hud()


def _spectrum(img, shape):
    pad = np.zeros(shape, np.float32)
    pad[:img.shape[0], :img.shape[1]] = img
    return cv2.dft(pad)  # вещественный вход, упакованный спектр CCS


class _View:
    """Выпрямленный кадр: цвет без среднего, что видно, и то, что нужно для сравнения с любой раскладкой."""

    def __init__(self, lab, seen, tables, px):
        mx, my = tables[px]
        lab = np.float32(cv2.remap(lab, mx, my, cv2.INTER_LINEAR))
        self.px, self.lab = px, lab
        self.seen = np.float32(cv2.remap(seen, mx, my, cv2.INTER_NEAREST, borderValue=0) > 0)
        self.total = float(self.seen.sum())
        self.h, self.w = self.seen.shape
        if not self.total:
            return
        self.color = (lab - (lab * self.seen[..., None]).sum((0, 1)) / self.total) * self.seen[..., None]
        self.square = (self.color ** 2).sum(2)
        self.shape, self.spectra = None, None

    def fit(self, shape):
        """Спектры под размер холста: пока размер тот же, считать заново незачем."""
        if shape != self.shape:
            self.shape = shape
            self.spectra = [_spectrum(self.seen, shape)] + [_spectrum(self.color[..., c], shape) for c in range(3)]


def _correlate(cover, spectra):
    """Для каждого сдвига кадра по раскладке: сумма значений кадра там, где раскладка закрашена."""
    return [cv2.idft(cv2.mulSpectrums(cover, s, 0, conjB=True), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE) for s in spectra]


def _box_sums(img, x0, x1, y0, y1, nx, ny):
    """Для каждого сдвига кадра (i, j): сумма img внутри прямоугольника [x0, x1) x [y0, y1) холста. Через интегральное изображение."""
    table = cv2.integral(np.float64(img), sdepth=cv2.CV_64F)
    h, w = img.shape
    xa, xb = np.clip(x0 - np.arange(nx), 0, w), np.clip(x1 - np.arange(nx), 0, w)
    ya, yb = np.clip(y0 - np.arange(ny), 0, h), np.clip(y1 - np.arange(ny), 0, h)
    return (table[yb][:, xb] - table[ya][:, xb] - table[yb][:, xa] + table[ya][:, xa]).astype(np.float32)


def canvas_size(px):
    """Холст: все места, куда при всех положениях камеры попадает окно."""
    return int((CAM_X[1] - CAM_X[0] + SPAN_X[1] - SPAN_X[0]) * px), int((CAM_Y[1] - CAM_Y[0] + SPAN_Y[1] - SPAN_Y[0]) * px)


def canvas_origin(px):
    """Где на холсте левый верхний угол карты."""
    return int(round(-(CAM_X[0] + SPAN_X[0]) * px)), int(round(-(CAM_Y[0] + SPAN_Y[0]) * px))


class Layout:
    """Одна раскладка: её клетки и слои на холсте вокруг карты."""

    def __init__(self, name, cells):
        self.name = name
        self.cells = CODES[np.frombuffer(cells.encode("ascii"), np.uint8)].reshape(SIZE, SIZE)
        self.tracked = []  # слои при отслеживании: они нужны на каждом шаге

    def layers(self, px):
        """Слои классов на холсте: от места, где окно начинается при самой левой и верхней камере, до самого дальнего.
        Окно выпрямлено по верхушкам стен, а земля на кадре ниже на DROP: поэтому вода сдвинута вниз, а между верхушкой стены
        и её основанием видна передняя грань. Что ближе к камере, закрывает то, что дальше: стена, куст, грань, вода."""
        if px == TRACK_PX and self.tracked:
            return self.tracked
        w, h = canvas_size(px)
        ox, oy = canvas_origin(px)
        inside = np.zeros((h, w), np.float32)
        inside[oy:oy + SIZE * px, ox:ox + SIZE * px] = 1

        def cells(kind):
            canvas = np.zeros((h, w), np.float32)
            canvas[oy:oy + SIZE * px, ox:ox + SIZE * px] = cv2.resize(np.float32(self.cells == kind), (SIZE * px, SIZE * px)[:2],
                                                                     interpolation=cv2.INTER_NEAREST)[:h - oy, :w - ox]
            return canvas
        drop = int(round(DROP / FY * px))
        wall, bush = cells(WALL), cells(BUSH)
        front = np.roll(wall, drop, axis=0) * (1 - wall) * (1 - bush) * inside
        water = np.roll(cells(WATER), drop, axis=0) * (1 - wall) * (1 - bush) * (1 - front) * inside
        found = [layer for layer in (wall, front, bush, water) if layer.any()]
        if px == TRACK_PX:
            self.tracked = found
        return found


class Land:
    """Что раскладка говорит про видимую часть карты: маски земли уменьшенного кадра."""

    def __init__(self, cells, cam, shape, scale):
        m = ground_matrix(cam, scale) @ np.array([[1.0, 0, 0.5], [0, 1.0, 0.5], [0, 0, 1.0]])  # центр пикселя раскладки
        size = (shape[1], shape[0])
        kinds = cv2.warpPerspective(cells + 1, m, size, flags=cv2.INTER_NEAREST, borderValue=0)
        self.outside = kinds == 0
        self.walls = kinds == WALL + 1
        self.bush = kinds == BUSH + 1
        self.water = kinds == WATER + 1
        self.boxes = kinds == BOX + 1


@dataclass
class Fix:
    """Где сейчас камера и на какой карте."""
    layout: str
    cam: tuple
    cells: np.ndarray   # клетки этой карты в этом бою: без сломанных

    def to_cell(self, point):
        return to_cell(point[0], point[1], self.cam)

    def to_screen(self, cell):
        return to_screen(cell[0], cell[1], self.cam)

    def land(self, shape, scale):
        return Land(self.cells, self.cam, shape, scale)

    def router(self):
        """Волновой поиск по клеткам всей карты: стены, вода и ящики не пускают."""
        return Router(~np.isin(self.cells, (WALL, WATER, BOX)), cell=1)

    def bushes(self):
        return self.cells == BUSH

    def kind_at(self, cell):
        return self.cells[min(max(int(cell[1]), 0), SIZE - 1), min(max(int(cell[0]), 0), SIZE - 1)]

    def bush_depth(self):
        """Для каждой клетки и её долей: сколько клеток до края куста. Снаружи куста — 0."""
        mask = cv2.resize(np.uint8(self.cells == BUSH), (SIZE * DEPTH_PX, SIZE * DEPTH_PX), interpolation=cv2.INTER_NEAREST)
        return cv2.distanceTransform(mask, cv2.DIST_L2, 3) / DEPTH_PX

    def clear_line(self, a, b):
        """Нет ли стены на прямой между двумя точками (клетки). Вода и кусты снаряду не мешают. У самих концов не считаем:
        боец и цель стоят вплотную к стенам, и одна задетая доля клетки — это угол, а не стена на пути."""
        length = np.hypot(b[0] - a[0], b[1] - a[1])
        if length <= 2 * LINE_SKIP:
            return True
        ts = np.arange(LINE_SKIP, length - LINE_SKIP, LINE_STEP) / length
        xs = np.clip((a[0] + (b[0] - a[0]) * ts).astype(int), 0, SIZE - 1)
        ys = np.clip((a[1] + (b[1] - a[1]) * ts).astype(int), 0, SIZE - 1)
        return (self.cells[ys, xs] == WALL).sum() < LINE_HITS


class Atlas:
    """Все раскладки Столкновения и какие варианты карт на них стоят."""

    def __init__(self, path=DATA):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        self.cells = data["layouts"]
        self.locations = data["locations"]
        self.names = {}  # имя раскладки -> имя карты
        for loc in self.locations:
            if loc["name"]:
                self.names.setdefault(loc["map"], loc["name"])
        self.built = {}

    def layout(self, name):
        if name not in self.built:
            self.built[name] = Layout(name, self.cells[name])
        return self.built[name]

    def for_mode(self, mode):
        """Раскладки режима: сначала те, что сейчас в игре. Выключенный вариант карты, у которой есть включённый, не нужен:
        раскладка обычно почти та же. Без режима — все."""
        found = [loc for loc in self.locations if not mode or loc["mode"] == mode]
        on = {loc["name"] for loc in found if loc["on"]}
        found = [loc for loc in found if loc["on"] or loc["name"] not in on]
        found.sort(key=lambda loc: not loc["on"])
        return list(dict.fromkeys(loc["map"] for loc in found)) or list(self.cells)

    def variants(self, name, mode=None):
        """Другие раскладки той же карты в этом режиме."""
        title = self.names.get(name)
        found = [loc for loc in self.locations if title and loc["name"] == title and (not mode or loc["mode"] == mode)]
        found = [loc for loc in found if loc["on"]] or found
        return [m for m in dict.fromkeys(loc["map"] for loc in found) if m != name]

    def for_name(self, text, mode=None):
        """Раскладки карты по имени, прочитанному в лобби: одно имя бывает у нескольких. [] — не узнали."""
        key = ocr.normalize(text)
        if not key:
            return []
        titles = {ocr.normalize(loc["name"]) for loc in self.locations if loc["name"]}
        if key not in titles:
            close = difflib.get_close_matches(key, titles, n=1, cutoff=0.75)  # OCR мог ошибиться в букве
            if not close:
                return []
            key = close[0]
        found = [loc for loc in self.locations if ocr.normalize(loc["name"]) == key]
        found = [loc for loc in found if loc["mode"] == mode] or found
        found = [loc for loc in found if loc["on"]] or found
        return list(dict.fromkeys(loc["map"] for loc in found))


class Locator:
    """Следит, где камера. update — на каждом шаге боя, он сам решает, сколько тратить времени."""

    def __init__(self, gas_hsv=(), path=DATA):
        self.atlas = None
        try:
            self.atlas = Atlas(path)
        except (OSError, ValueError, KeyError) as e:
            log(f"Раскладки карт не загрузились ({e}): вижу стены и кусты только по цвету")
        self.gas_hsv = list(gas_hsv)
        self.mode = None      # solo, duo, trio: какие карты перебирать
        self.hint = []        # раскладки карты, которую только что прочитали в лобби
        self.last = None      # на какой раскладке играли в прошлый раз
        self.tables = {px: _table(px) for px in (SEARCH_PX, TRACK_PX)}
        self.reset()

    def set_map(self, text, mode=None):
        """Имя карты из лобби. Одно имя бывает у нескольких раскладок: какая из них, видно уже в бою."""
        self.mode = mode or self.mode
        if not self.atlas:
            return
        self.hint = self.atlas.for_name(text, self.mode)
        if text and not self.hint:
            log(f"Карты «{text}» нет в таблицах: узнаю её по стенам")
        elif self.hint:
            log(f"Карта в лобби: {text}")

    def reset(self):
        """Новый бой: камеру ищем заново, сломанное снова целое. Сначала пробуем то, что прочитали в лобби,
        а если в лобби бот не заходил («Играть снова») — карту прошлого боя, но ей верим строже: её могли сменить."""
        self.fix = None
        self.layout = None      # отслеживаемая раскладка
        self.cam = None
        self.cells = None
        self.last_lock = None   # на какой раскладке камера находилась в этом бою
        self.locked_at = 0.0
        self.sure = None        # в какой карте уверены: на ней и ищем, если камера потерялась
        self.rejected = set()   # какие раскладки не подошли в этом бою
        self.in_walls = deque(maxlen=WALL_WINDOW)  # стоял ли боец внутри стены или воды на последних кадрах
        self.variant_at = 0.0
        self.gain = {}          # другая раскладка той же карты -> насколько она подошла лучше этой
        self.typical = None     # обычный R² на этой карте
        self.good_at = 0.0      # когда кадр последний раз подтвердил камеру
        self.next_at = 0.0
        self.quick = self.hint or ([self.last] if self.last else [])
        self.need = SEARCH_MIN if self.hint else SEARCH_LAST
        self.hint = []
        self.tried = deque()    # очередь раскладок этого круга
        self.round = {}         # раскладка -> (R², камера) на этом круге
        self.rounds = 0         # сколько кругов прошло
        self.streak = (None, 0, None, 0.0)  # (раскладка, сколько кругов подряд лучшая, её камера, когда)
        self.base = None        # насколько клетка отличалась от пола, когда её увидели в первый раз
        self.votes = None       # сколько раз подряд клетка выглядела как пол
        self.broken = 0
        self.seen_at = 0.0
        self.located = 0.0      # сколько секунд боя камера известна
        self.started = None
        self.lost_times = 0
        self.views = {}

    def share(self, now):
        """Какую долю боя камера была известна."""
        return self.located / (now - self.started) if self.started is not None and now > self.started else 0.0

    # --- на каждом шаге боя ---

    def update(self, small, now, me=None):
        """small — кадр боя, уменьшенный в SCALE раз, me — где боец на кадре 1280x720, если его видно. Текущий Fix или None."""
        if not self.atlas:
            return None
        if self.started is None:
            self.started = self.seen_at = now
        if self.fix:
            self.located += now - self.seen_at
        self.seen_at = now
        if now < self.next_at:
            return self.fix
        if self.layout:
            self._prepare(small)
            self.next_at = now + TRACK_EVERY
            self._track(now, me)
        else:
            if not self.tried:  # весь круг на одном кадре: иначе карты сравниваются на разных кадрах, а R² от кадра зависит сильно
                self._prepare(small)
            self._search(now)
        return self.fix

    def _prepare(self, small):
        """Цвет кадра и что на нём принимать в расчёт: не интерфейс, не газ, не надписи."""
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        seen = HUD.copy() if small.shape[:2] == HUD.shape else np.full(small.shape[:2], 255, np.uint8)
        seen[lab[..., 0] > BRIGHT_L] = 0
        if self.gas_hsv:
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            for lo, hi in self.gas_hsv:
                seen[cv2.inRange(hsv, lo, hi) > 0] = 0
        self.lab, self.seen = lab, seen
        self.views = {}

    def _view(self, px):
        if px not in self.views:
            self.views[px] = _View(self.lab, self.seen, self.tables, px)
        return self.views[px]

    # --- поиск ---

    def _search(self, now):
        """Одна раскладка за шаг: боец в это время не стоит."""
        if not self.tried:
            names = self.quick or self.atlas.for_mode(self.mode)
            self.tried = deque(name for name in names if name not in self.rejected)
            self.round = {}
            if not self.tried:  # ничего не подошло: начнём сначала
                self.rejected.clear()
                return
        if not self.quick and self.rounds >= SLOW_ROUNDS:
            self.next_at = now + SLOW_EVERY
        name = self.tried.popleft()
        score, cam = self._best(self.atlas.layout(name))
        if cam is not None:
            self.round[name] = (score, cam)
        if not self.tried:
            self._end_round(now)

    def _end_round(self, now):
        """Круг по всем раскладкам окончен: лучшая должна быть заметно лучше остальных, а камера на ней не должна прыгать."""
        self.rounds += 1
        ranked = sorted(self.round.items(), key=lambda kv: -kv[1][0])
        if ranked and ranked[0][1][0] >= (self.need if self.quick else SEARCH_MIN):
            name, (score, cam) = ranked[0]
            was, count, where, when = self.streak
            steady = was == name and np.hypot(cam[0] - where[0], cam[1] - where[1]) <= CAM_SLACK + CAM_SPEED * (now - when)
            count = count + 1 if steady else 1
            self.streak = (name, count, cam, now)
            # в подсказке одна карта: её варианты и так почти одинаковые, отрыв от них не нужен
            runner = 0.0 if self.quick else next((s for other, (s, _) in ranked[1:] if not self._same_here(name, other, cam)), 0.0)
            if count >= CONFIRM and score >= runner * MARGIN:
                self._lock(name, cam, now)
                return
        else:
            self.streak = (None, 0, None, now)
        if self.quick:
            self.next_at = now + ROUND_GAP
            if self.rounds >= QUICK_ROUNDS and not self.sure:  # в лобби читали другую карту, она уже сменилась или это не она
                self.quick, self.rounds = [], 0

    def _same_here(self, a, b, cam):
        """Две раскладки там, где сейчас камера, почти не отличаются или это одна карта в разных вариантах."""
        if self.atlas.names.get(a) == self.atlas.names.get(b):
            return True
        x0, x1 = max(int(cam[0]) + SPAN_X[0], 0), int(cam[0]) + SPAN_X[1]
        y0, y1 = max(int(cam[1]) + SPAN_Y[0], 0), int(cam[1]) + SPAN_Y[1]
        return (self.atlas.layout(a).cells[y0:y1, x0:x1] != self.atlas.layout(b).cells[y0:y1, x0:x1]).mean() < SAME_HERE

    def _best(self, layout):
        """Лучшее место камеры на раскладке по всей карте: (R², камера) или (0, None)."""
        px = SEARCH_PX
        view = self._view(px)
        if not view.total:
            return 0.0, None
        w, h = canvas_size(px)
        r2 = self._r2(layout, view, 0, 0, w, h)
        _, score, _, (i, j) = cv2.minMaxLoc(r2)
        return float(score), (i / px + CAM_X[0], j / px + CAM_Y[0])

    @staticmethod
    def _r2(layout, view, x, y, w, h):
        """R² для каждого сдвига окна в куске холста (x, y, w, h).
        R² = разброс средних цветов по классам клеток / весь разброс цвета, считая только то, что попало на карту.
        Пол — всё, что на карте и не стена, не куст и не вода: его суммы получаются вычитанием, спектров это экономит много."""
        px = view.px
        nx, ny = w - view.w + 1, h - view.h + 1
        shape = cv2.getOptimalDFTSize(h), cv2.getOptimalDFTSize(w)
        view.fit(shape)
        ox, oy = canvas_origin(px)
        x0, x1, y0, y1 = ox - x, ox - x + SIZE * px, oy - y, oy - y + SIZE * px
        n_map, *sums, square = [_box_sums(img, x0, x1, y0, y1, nx, ny) for img in
                                (view.seen, view.color[..., 0], view.color[..., 1], view.color[..., 2], view.square)]
        inside = np.maximum(n_map, 1)
        whole = sum(s ** 2 for s in sums) / inside
        between = -whole
        n_floor = inside.copy()
        for layer in layout.layers(px):
            n, *parts = _correlate(_spectrum(layer[y:y + h, x:x + w], shape), view.spectra)
            n = np.maximum(n[:ny, :nx], 1)
            for c, part in enumerate(parts):
                part = part[:ny, :nx]
                between = between + part ** 2 / n
                sums[c] = sums[c] - part
            n_floor = n_floor - n
        between = between + sum(s ** 2 for s in sums) / np.maximum(n_floor, 1)
        r2 = between / np.maximum(square - whole, 1)
        r2[inside < MIN_COVER * view.total] = 0
        return np.float32(np.clip(r2, 0, 1))

    # --- когда карта нашлась ---

    def _lock(self, name, cam, now):
        new = self.last_lock != name  # камеру нашли заново на той же карте — сломанное остаётся сломанным
        self.layout = self.atlas.layout(name)
        self.cam = cam
        self.typical = None
        self.good_at = self.locked_at = now
        self.next_at = 0.0
        self.in_walls.clear()
        self.gain = {}
        self.last = self.last_lock = name
        if new:
            self.cells = self.layout.cells.copy()
            self.base = np.zeros((SIZE, SIZE), np.float32)
            self.votes = np.zeros((SIZE, SIZE), np.uint8)
            self.broken = 0
            log(f"Карта: {self.atlas.names.get(name, name)} ({name}), камера в клетке {cam[0]:.0f}, {cam[1]:.0f}")
        self.fix = Fix(name, cam, self.cells)

    def respawning(self):
        """Боец погиб: камера потом прыгнет, поэтому, когда он вернётся, искать её сразу на той же карте."""
        if self.layout:
            self._search_again([self.layout.name], 0.0)

    def _search_again(self, quick, now):
        self.quick, self.need = quick, SEARCH_MIN if self.sure else SEARCH_LAST
        self.layout, self.fix, self.cam = None, None, None
        self.tried.clear()
        self.round, self.rounds = {}, 0
        self.streak = (None, 0, None, now)

    def _lose(self, now):
        """Камеру потеряли: ищем заново на той же карте, а несколько раз подряд — значит, карта не та."""
        self.lost_times += 1
        name = self.layout.name
        if self.sure == name or self.lost_times < WRONG_LOSSES:
            log(f"Потерял камеру на карте {name}: ищу её")
            self._search_again([name], now)
        else:
            self._reject(name, now)

    def _reject(self, name, now):
        log(f"Карта {name} не подходит: ищу другую")
        self.rejected.add(name)
        self.last_lock = None
        self._search_again([], now)

    # --- отслеживание ---

    def _track(self, now, me):
        """Камера от прошлого места далеко не уезжает. Плохой кадр (газ, вспышка) её не двигает."""
        score, cam = self._near()
        if cam is not None and score >= TRACK_MIN and (self.typical is None or score >= TRACK_SHARE * self.typical):
            self.cam, self.good_at = cam, now
            self.typical = score if self.typical is None else 0.9 * self.typical + 0.1 * score
            self.lost_times = 0
            self._watch_cells(cam)
            if me is not None and self._wrong_place(me, cam, now):
                return
            self._check_variants(score, now)
            if not self.sure and now - self.locked_at >= SURE_AFTER and self.typical >= SURE_SCORE:
                self.sure = self.layout.name
            self.fix = Fix(self.layout.name, cam, self.cells)
        elif now - self.good_at > LOST_AFTER:
            self._lose(now)
        elif now - self.good_at > STALE_AFTER:
            self.fix = None

    def _wrong_place(self, me, cam, now):
        """Боец раз за разом стоит внутри стены или в воде: значит, карта не та. А если в карте уверены, то этой стены уже нет."""
        x, y = to_cell(me[0], me[1], cam)
        x, y = min(max(int(x), 0), SIZE - 1), min(max(int(y), 0), SIZE - 1)
        self.in_walls.append(self.cells[y, x] in (WALL, WATER))
        if sum(self.in_walls) < WALL_HITS:
            return False
        self.in_walls.clear()
        if not self.sure:
            self._reject(self.layout.name, now)
            return True
        if self.cells[y, x] == WALL:
            self.cells[y, x] = FREE
        return False

    def _check_variants(self, score, now):
        """Одно имя бывает у нескольких раскладок, а отличаются они в паре мест: когда такое место видно, разница копится."""
        if now < self.variant_at:
            return
        self.variant_at = now + VARIANT_EVERY
        for name in self.atlas.variants(self.layout.name, self.mode):
            other, _ = self._near(self.atlas.layout(name))
            self.gain[name] = max(self.gain.get(name, 0.0) + other - score, 0.0)
            if self.gain[name] >= VARIANT_GAIN:
                log(f"Раскладка карты уточнилась: {self.layout.name} -> {name}")
                self.last_lock, self.sure = None, name if self.sure else None
                self._lock(name, self.cam, now)
                return

    def _near(self, layout=None):
        """Лучшее место камеры рядом с прошлым: (R², камера)."""
        px = TRACK_PX
        view = self._view(px)
        if not view.total:
            return 0.0, None
        radius = int(TRACK_RADIUS * px)
        ix, iy = int(round((self.cam[0] - CAM_X[0]) * px)), int(round((self.cam[1] - CAM_Y[0]) * px))
        full_w, full_h = canvas_size(px)
        x, y = max(ix - radius, 0), max(iy - radius, 0)
        x2, y2 = min(ix + radius, full_w - view.w), min(iy + radius, full_h - view.h)
        if x2 < x or y2 < y:
            return 0.0, None
        r2 = self._r2(layout or self.layout, view, x, y, x2 - x + view.w, y2 - y + view.h)
        _, score, _, (i, j) = cv2.minMaxLoc(r2)
        return float(score), ((i + x) / px + CAM_X[0], (j + y) / px + CAM_Y[0])

    def _watch_cells(self, cam):
        """Сломанные стены и кусты: клетка цветом как пол, хотя по раскладке не пол. Снова выглядит как была (кусты отрастают,
        а бывает, что клетку перепутали) — возвращаем. Стена, которая с самого начала цветом как пол, — это ящик или бочка
        другой расцветки, её не трогаем."""
        px = TRACK_PX
        view = self._view(px)
        left, top = cam[0] + SPAN_X[0], cam[1] + SPAN_Y[0]
        x0, y0 = int(np.ceil(left)), int(np.ceil(top))  # первая целая клетка в окне
        ax, ay = int(round((x0 - left) * px)), int(round((y0 - top) * px))
        cols, rows = (view.w - ax) // px, (view.h - ay) // px
        if cols <= 0 or rows <= 0:
            return
        size = (cols, rows)
        lab, seen = view.lab[ay:ay + rows * px, ax:ax + cols * px], view.seen[ay:ay + rows * px, ax:ax + cols * px]
        share = cv2.resize(seen, size, interpolation=cv2.INTER_AREA)  # сколько клетки видно
        color = cv2.resize(lab * seen[..., None], size, interpolation=cv2.INTER_AREA) / np.maximum(share[..., None], 1e-3)
        xs, ys = np.arange(cols) + x0, np.arange(rows) + y0
        keep_x, keep_y = (xs >= 0) & (xs < SIZE), (ys >= 0) & (ys < SIZE)
        gx, gy = np.meshgrid(xs[keep_x], ys[keep_y])
        color, share = color[keep_y][:, keep_x], share[keep_y][:, keep_x]
        whole = share >= CELL_SEEN
        plan, now = self.layout.cells[gy, gx], self.cells[gy, gx]  # что в клетке по раскладке и что там сейчас
        floor = whole & (plan == FREE)
        if floor.sum() < MIN_CELLS:
            return
        floor_color = np.median(color[floor], axis=0)
        to_floor = np.linalg.norm(color - floor_color, axis=2)
        new = whole & (self.base[gy, gx] == 0)
        self.base[gy[new], gx[new]] = to_floor[new] + 1e-3
        change = np.zeros(plan.shape, bool)
        for kind in (WALL, BUSH):
            cells = whole & (plan == kind)
            intact = cells & (now == kind)
            if intact.sum() < MIN_CELLS:
                continue
            contrast = np.linalg.norm(np.median(color[intact], axis=0) - floor_color)
            if contrast < BROKEN_CONTRAST:  # на этой карте их цветом от пола не отличить
                continue
            like = intact & (to_floor < BROKEN_NEAR * contrast)
            change |= like & (self.base[gy, gx] >= BROKEN_NEAR * contrast) if kind == WALL else like
            change |= cells & (now == FREE) & (to_floor > BROKEN_BACK * contrast)
        # ящиков на экране бывает один-два, общего цвета не посчитать: ящик пропал, если клетка цветом как пол
        change |= whole & (plan == BOX) & (now == BOX) & (to_floor < BOX_SEEN)
        votes = self.votes[gy, gx] + change
        self.votes[gy, gx] = np.where(change, votes, 0)
        flip = change & (votes >= BROKEN_VOTES)
        if flip.any():
            self.cells[gy[flip], gx[flip]] = np.where(now[flip] == FREE, plan[flip], FREE)
            self.votes[gy[flip], gx[flip]] = 0
            self.broken = int((self.cells != self.layout.cells).sum())
