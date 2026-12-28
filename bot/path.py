"""Обход стен: поиск пути по сетке видимого экрана (волновой алгоритм).
Стены раздуваются на радиус бойца, чтобы путь не задевал углы. Если до цели не дойти, путь ведёт в ближайшую к ней
доступную точку. Боец идёт к самой дальней точке пути, до которой по прямой нет препятствий."""
from collections import deque

import cv2
import numpy as np

from . import arena

CELL = 3          # размер клетки сетки в пикселях уменьшенного кадра (×4 = 12 пикселей кадра 1280x720)
RADIUS = 4        # на сколько раздувать препятствия: примерно радиус бойца (уменьшенный кадр)
LOOKAHEAD = 30    # как далеко вдоль пути искать точку, куда идти по прямой (клеток)
VECTOR_DEPTH = 45  # когда цель — направление («прочь от врага»): как далеко искать точку, куда уйти (клеток)
RETREAT_DEPTH = 20  # локальный манёвр от врагов, около шести клеток карты
ESCAPE_PATH = 1.0  # побег от газа: сколько запаса от газа (пикселей уменьшенного кадра) стоит лишняя клетка пути
ESCAPE_HEADING = 0.5  # и сколько — клетка в сторону от газа, откуда он наступает
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RADIUS + 1, 2 * RADIUS + 1))


def build_grid(obstacles, avoid=None):
    """Сетка: True — можно идти. obstacles — маска стен (раздувается), avoid — маска, куда просто не надо (газ)."""
    mask = cv2.dilate(obstacles.astype(np.uint8) * 255, _KERNEL)
    if avoid is not None:
        mask |= avoid.astype(np.uint8) * 255
    h, w = mask.shape
    return cv2.resize(mask, (w // CELL, h // CELL), interpolation=cv2.INTER_AREA) < 128


class Router:
    def __init__(self, free, cell=CELL):
        """free — сетка: на экране (cell — сколько пикселей уменьшенного кадра в клетке) или вся карта по клеткам раскладки (cell=1)."""
        self.free = free
        self.cell = cell
        self.h, self.w = free.shape
        self.dist = self.prev = None
        self.start = None

    def _flood(self, start):
        """Волна от бойца: расстояние до каждой клетки и откуда в неё пришли. Углы не срезаем."""
        result = arena.flood(self.free, start)
        if result is not None:
            self.dist, self.prev = result
            return
        h, w = self.h, self.w
        free = self.free.ravel().tolist()
        dist = [-1] * (w * h)
        prev = [-1] * (w * h)
        first = start[1] * w + start[0]
        dist[first] = 0
        queue = deque([first])
        while queue:
            i = queue.popleft()
            d = dist[i] + 1
            y, x = divmod(i, w)
            left, right, up, down = x > 0, x < w - 1, y > 0, y < h - 1
            for ok, j in ((left, i - 1), (right, i + 1), (up, i - w), (down, i + w)):
                if ok and free[j] and dist[j] < 0:
                    dist[j], prev[j] = d, i
                    queue.append(j)
            for ok, j, a, b in ((left and up, i - w - 1, i - 1, i - w), (right and up, i - w + 1, i + 1, i - w),
                                (left and down, i + w - 1, i - 1, i + w), (right and down, i + w + 1, i + 1, i + w)):
                if ok and free[j] and free[a] and free[b] and dist[j] < 0:
                    dist[j], prev[j] = d, i
                    queue.append(j)
        self.dist = np.array(dist, np.int32).reshape(h, w)
        self.prev = prev

    def _nearest_free(self, x, y):
        ys, xs = np.nonzero(self.free)
        if not len(xs):
            return None
        i = np.argmin((xs - x) ** 2 + (ys - y) ** 2)
        return int(xs[i]), int(ys[i])

    def _prepare(self, me):
        x = min(max(int(me[0] / self.cell), 0), self.w - 1)
        y = min(max(int(me[1] / self.cell), 0), self.h - 1)
        start = (x, y) if self.free[y, x] else self._nearest_free(x, y)  # стоим впритык к стене
        if start is None:
            return None
        if start != self.start or self.dist is None:
            self._flood(start)
            self.start = start
        return x, y

    def to_point(self, me, goal):
        """me и goal — в пикселях уменьшенного кадра. Единичный вектор, куда идти, или None — уже пришли."""
        real = self._prepare(me)
        if real is None:
            return None
        return self._step(real, *self._reachable(goal))

    def _reachable(self, goal):
        """Ближайшая к цели достижимая клетка; среди равных — та, куда идти меньше."""
        gx, gy = goal[0] / self.cell, goal[1] / self.cell
        ys, xs = np.nonzero(self.dist >= 0)
        i = np.argmin((xs - gx) ** 2 + (ys - gy) ** 2 + 0.01 * self.dist[ys, xs])
        return int(xs[i]), int(ys[i])

    def route(self, me, goal):
        """Клетки пути от бойца к цели или к ближайшей к ней достижимой клетке."""
        if self._prepare(me) is None:
            return []
        return self._cells(*self._reachable(goal))

    def nearest_of(self, me, mask, allowed=None, bonus=None):
        """Какую из клеток маски быстрее всего достичь: клетка или None. allowed(x, y) — можно ли туда идти,
        bonus — на сколько клеток пути лучше эта клетка, чем другие."""
        if self._prepare(me) is None:
            return None
        ys, xs = np.nonzero((self.dist >= 0) & mask)
        cost = self.dist[ys, xs] if bonus is None else self.dist[ys, xs] - bonus[ys, xs]
        for i in np.argsort(cost):
            if allowed is None or allowed(int(xs[i]), int(ys[i])):
                return int(xs[i]), int(ys[i])
        return None

    def along(self, me, vector):
        """Уйти в сторону vector, насколько позволяют стены. Единичный вектор, куда идти, или None."""
        real = self._prepare(me)
        if real is None:
            return None
        ys, xs = np.nonzero((self.dist >= 0) & (self.dist <= VECTOR_DEPTH))
        dx, dy = xs - real[0], ys - real[1]
        score = dx * vector[0] + dy * vector[1] - 0.5 * np.abs(dy * vector[0] - dx * vector[1])
        i = np.argmax(score)
        return self._step(real, int(xs[i]), int(ys[i]))

    def retreat(self, me, enemies, clearance, margin):
        """Ищем выход между противниками. Учитываем ближайшего к каждой точке, длину обхода и газ."""
        real = self._prepare(me)
        if real is None or not enemies:
            return None
        ys, xs = np.nonzero((self.dist >= 0) & (self.dist <= RETREAT_DEPTH))
        # По диагонали за то же время не пройти в 1,41 раза дальше, чем по прямой.
        within = (xs - real[0]) ** 2 + (ys - real[1]) ** 2 <= RETREAT_DEPTH ** 2
        ys, xs = ys[within], xs[within]
        if not len(xs):
            return None
        px, py = xs * self.cell, ys * self.cell
        gap = np.minimum.reduce([np.hypot(px - ex, py - ey) for ex, ey in enemies])
        gas = np.maximum(margin - clearance[py, px], 0)
        score = gap - 2 * gas - 0.35 * self.cell * self.dist[ys, xs]
        i = np.argmax(score)
        return self._step(real, int(xs[i]), int(ys[i]))

    def escape(self, me, clearance, heading=None):
        """Уйти от газа: в доступную точку, где запас от него больше, а путь короче.
        clearance — расстояние до газа для каждого пикселя уменьшенного кадра, heading — куда отступать (единичный
        вектор или None): за клубами газа тоже бывает пусто, но там его зона. (Единичный вектор или None, запас в точке)."""
        real = self._prepare(me)
        if real is None:
            return None, 0.0
        ys, xs = np.nonzero(self.dist >= 0)
        safe = clearance[ys * self.cell, xs * self.cell]
        score = safe - ESCAPE_PATH * self.dist[ys, xs]
        if heading is not None:
            score = score + ESCAPE_HEADING * ((xs - real[0]) * heading[0] + (ys - real[1]) * heading[1])
        # Глубоко в газе цена пути может превысить весь выигрыш. Любой выход лучше остановки.
        if clearance[real[1] * self.cell, real[0] * self.cell] == 0 and np.any(safe > 0):
            score[safe == 0] = -np.inf
        i = np.argmax(score)
        return self._step(real, int(xs[i]), int(ys[i])), float(safe[i])

    def _indices(self, gx, gy):
        path = []
        i = gy * self.w + gx
        while i >= 0:
            path.append(i)
            i = int(self.prev[i])
        path.reverse()  # от бойца к цели
        return path

    def _cells(self, gx, gy):
        return [divmod(i, self.w)[::-1] for i in self._indices(gx, gy)]

    def _step(self, real, gx, gy):
        path = self._indices(gx, gy)
        target = None
        for i in path[1:LOOKAHEAD]:
            y, x = divmod(i, self.w)
            if self._line_clear(real[0], real[1], x, y):
                target = (x, y)
            elif target is not None:
                break
        if target is None:
            if len(path) < 2:
                return None
            y, x = divmod(path[1], self.w)
            target = (x, y)
        dx, dy = target[0] - real[0], target[1] - real[1]
        n = np.hypot(dx, dy)
        return np.array([dx / n, dy / n]) if n > 0 else None

    def _line_clear(self, x0, y0, x1, y1):
        """От центра до центра, проверяя каждую пересечённую клетку и обе стороны угла, как в _flood."""
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx, sy = (1 if x1 > x0 else -1), (1 if y1 > y0 else -1)
        ix = iy = 0
        while ix < dx or iy < dy:
            # Сравниваем расстояния вдоль луча до следующей вертикальной и горизонтальной границ.
            cross = (2 * ix + 1) * dy - (2 * iy + 1) * dx
            if cross == 0 and not (self.free[y0, x0 + sx] and self.free[y0 + sy, x0]):
                return False
            if cross <= 0:
                x0 += sx
                ix += 1
            if cross >= 0:
                y0 += sy
                iy += 1
            if not self.free[y0, x0]:
                return False
        return True
