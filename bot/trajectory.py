"""Траектории в пикселях кадра 1280×720. Время в секундах."""
import math

import cv2
import numpy as np

from .layout import HUD_CIRCLES
from .vision import in_ranges

PROJECTILES = [((0, 130, 195), (6, 255, 255)), ((164, 125, 195), (179, 255, 255))]


def candidates(hsv, me, bodies, ranges):
    """На уменьшенном вчетверо поле исключаем интерфейс, тела и полоски здоровья."""
    mask = in_ranges(hsv, ranges)
    mask[:16] = 0
    mask[-10:] = 0
    for x, y, r in HUD_CIRCLES:
        cv2.circle(mask, (x // 4, y // 4), r // 4 + 2, 0, -1)
    for x, y, *_ in [me, *bodies]:
        x, y = int(x / 4), int(y / 4)
        cv2.rectangle(mask, (x - 11, y - 32), (x + 11, y + 6), 0, -1)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    points = []
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:].tolist(), centers[1:]):
        if 3 <= area <= 95 and max(w, h) <= min(15, 3 * min(w, h)) and area >= 0.25 * w * h:
            if math.hypot(cx * 4 - me[0], cy * 4 - me[1]) < 520:
                points.append((4 * cx + 1.5, 4 * cy + 1.5))
    return points if len(points) <= 42 else []  # вспышка


class Motion:
    def __init__(self):
        self.window = cv2.createHanningWindow((240, 144), cv2.CV_32F)
        self.reset()

    def reset(self):
        self.at = self.gray = self.me = None
        self.tracks = []
        self.shift = (0., 0.)

    def update(self, small, view, now, ranges):
        self.shift = (0., 0.)
        if view.lag or not view.me:
            self.reset()
            return []
        gray = np.float32(cv2.cvtColor(small[18:162, 40:280], cv2.COLOR_BGR2GRAY))
        points = candidates(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), view.me,
                            view.enemies + view.mates + view.boxes, ranges)
        before, dt = self.gray, now - self.at if self.at is not None else 0
        self.at, self.gray = now, gray
        if before is not None and 0.015 <= dt <= 0.32:
            # phaseCorrelate с окном меняет входные массивы на месте.
            (sx, sy), quality = cv2.phaseCorrelate(before, gray.copy(), self.window)
            if quality > 0.19 and math.hypot(sx, sy) * 4 < 260 * dt + 6:
                self.shift = sx * 4, sy * 4
        return self.track(points, view.me, dt)

    def track(self, points, me, dt):
        old, self.tracks = self.tracks, []
        prev_me, self.me = self.me, me
        if not prev_me or not 0.015 <= dt <= 0.155:
            self.tracks = [(x, y, None) for x, y in points]
            return []
        dx, dy = self.shift
        # Сначала продолжаем устойчивые треки. Каждая точка имеет одного предшественника.
        pairs = []
        for i, (x, y, speed) in enumerate(old):
            vx, vy = speed or (0, 0)
            for j, (cx, cy) in enumerate(points):
                error = math.hypot(cx - x - dx - vx * dt, cy - y - dy - vy * dt)
                if error < (12 + 240 * dt if speed else 1550 * dt + 5):
                    pairs.append((error, i, j))
        used, taken, threats = set(), set(), []
        for _, i, j in sorted(pairs):
            if i in used or j in taken:
                continue
            used.add(i)
            taken.add(j)
            x, y, prior = old[i]
            cx, cy = points[j]
            vx, vy = (cx - x - dx) / dt, (cy - y - dy) / dt
            if not 290 < math.hypot(vx, vy) < 1550:
                self.tracks.append((cx, cy, None))
                continue
            self.tracks.append((cx, cy, (vx, vy)))
            if prior is None or math.hypot(vx - prior[0], vy - prior[1]) > 360:
                continue
            # Оцениваем сближение относительно текущего движения своего бойца.
            rx, ry = cx - me[0], cy - me[1]
            ux, uy = (cx - x - me[0] + prev_me[0]) / dt, (cy - y - me[1] + prev_me[1]) / dt
            t = -(rx * ux + ry * uy) / max(ux * ux + uy * uy, 1)
            if 0.035 < t < 0.39 and math.hypot(rx + t * ux, ry + t * uy) < 38:
                threats.append((t, rx, ry, vx, vy))
        self.tracks.extend((x, y, None) for j, (x, y) in enumerate(points) if j not in taken)
        return sorted(threats)


def dodge_score(direction, threats):
    """Расстояние до ближайшего снаряда после манёвра с короткой задержкой на ввод."""
    dx, dy = direction
    score = 1.0
    for t, x, y, vx, vy in threats:
        delay = min(t, 0.045)
        x, y = x + vx * delay, y + vy * delay
        vx, vy = vx - 128 * dx, vy - 128 * dy
        reach = min(0.42, max(0., -(x * vx + y * vy) / max(1, vx * vx + vy * vy)))
        score = min(score, math.hypot(x + vx * reach, y + vy * reach) / 46.)
    return score


def predict(enemies, previous, velocities, dt, shift, me, cfg, latency):
    """Сглаженное упреждение с учётом сдвига камеры, задержки ввода и времени полёта."""
    lead, current = {}, {}
    if not previous or not 0.016 < dt < 0.32:
        return lead, current
    pairs = []
    for i, e in enumerate(enemies):
        for j, old in enumerate(previous):
            dx, dy = e[0] - old[0] - shift[0], e[1] - old[1] - shift[1]
            distance = math.hypot(dx, dy)
            if distance < 10 + 260 * dt:
                pairs.append((distance + 14 * abs(e[2] - old[2]), i, j, dx, dy))
    used = set()
    for _, i, j, dx, dy in sorted(pairs):
        e = enemies[i]
        if id(e) in current or j in used:
            continue
        used.add(j)
        vx, vy = dx / dt, dy / dt
        if math.hypot(dx, dy) < 2:
            vx = vy = 0.
        prior = velocities.get(id(previous[j]))
        confidence = 0.52
        if prior is not None:
            if prior[0] * vx + prior[1] * vy < 0:
                confidence = 0.17  # разворот
            elif vx or vy:
                vx, vy = 0.54 * vx + 0.46 * prior[0], 0.54 * vy + 0.46 * prior[1]
                confidence = 0.95
        current[id(e)] = vx, vy
        speed = cfg.get("projectile_speed", 0)
        if speed:
            delay = latency + cfg.get("attack_hold", .12)
            flight = math.hypot(e[0] - me[0], e[1] - me[1]) / speed
            horizon = min(.60, flight + delay)
        else:
            horizon = cfg["aim_lead"]
        factor = min(confidence * horizon, 68 / max(1, math.hypot(vx, vy)))
        lead[id(e)] = (vx * factor, vy * factor)
    return lead, current
