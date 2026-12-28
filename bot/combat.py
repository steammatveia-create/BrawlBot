"""Бой в Столкновении. Место зависит от того, сколько продержишься, поэтому тактика — выживание:
1. газ рядом — уйти от него;
2. враг близко: драться, если врагов не больше, чем нас с союзниками рядом, и здоровья хватает,
   иначе отступать, отстреливаясь;
3. союзник дерётся — идти помогать; союзник далеко — идти к нему, а если он за экраном — в сторону его маркера
   (Парное и Трио);
4. врагов рядом нет — ломать ящики (кубы силы делают сильнее);
5. совсем никого — спрятаться в кусте и ждать, шевелясь раз в пару секунд (иначе игра выкинет за неактивность).
Стреляет, только когда враг или ящик в радиусе атаки: пока атакуешь, здоровье не восстанавливается.
Оба союзника пали — до их возвращения сидеть в кусте и не стрелять: выжил один, значит, команда ещё в игре."""
import random
import time
from time import perf_counter_ns
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

import cv2
import numpy as np

from . import arena, ocr
from .layout import BOX, BUSH, HUD_CIRCLES, Locator, WALL, WATER
from .log import log
from .path import Router, build_grid
from .sight import CUBE_HSV, MARKER_FULL, Sight, nearest, off_map
from .vision import in_ranges
from .trajectory import Motion, PROJECTILES, dodge_score, predict

MAP_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="map")

UNIT ={"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
# Восемь направлений по углу с шагом 45°: 0° — вправо, 90° — вниз (ось y экрана смотрит вниз)
DIRECTIONS = [("right",), ("down", "right"), ("down",), ("down", "left"),
              ("left",), ("up", "left"), ("up",), ("up", "right")]
VECTORS = {d: np.sum([UNIT[k] for k in d], axis=0) / np.sqrt(len(d)) for d in DIRECTIONS}
CENTER = (640, 360)  # где считать бойца, если не нашли его на кадре

SCALE = 4           # движение, газ и кусты оцениваем по кадру, уменьшенному в 4 раза
MOTION_STEP = 0.25  # для оценки движения берём кадры с разницей не меньше 0.25 с, иначе сдвиг тонет в шуме
BAN_TIME = 1.5      # сколько не пробовать направление, в котором упёрлись
STUCK_CELLS = 0.5   # столько клеток карты прошёл за время проверки — значит, идёт: дрожь камеры меньше
# Расстояния до газа — в пикселях уменьшенного кадра (×4 в кадре 1280x720, клетка карты — около 10)
GAS_CLOSE = 9       # газ рисуется отдельными клубами: смыкаем их в сплошную зону этим ядром
GAS_MIN_AREA = 250  # пятна меньше этого — не газ, а кубы силы и эффекты
GAS_INSIDE = 6      # газ ближе этого — боец уже в газе, уходить важнее всего, даже в драке
GAS_MARGIN = 10     # запас: ближе к газу не подходить, даже когда дерёшься или убегаешь
GAS_NEAR = 30       # газ ближе этого — уходить, если никто не мешает; мирные пути тоже не ближе этого
GAS_CLEAR = 40      # раз начали уходить — идти, пока не будет столько; цели ближе этого к газу не брать
GAS_SAFE = 60       # дальше этого от газа уже всё равно: уходим в ближайшую такую точку
GAS_STEP = 12       # насколько вперёд смотреть, приближает ли направление к газу
GAS_MEMORY = 15.0   # сколько секунд помнить, где был газ, когда он ушёл с экрана (он не отступает)
GAS_WEIGHT = 3.0    # насколько сильно избегать направлений, ведущих к газу
GAS_FAR = 999.0     # расстояние до газа, когда его не видно
GAS_BODY = 14       # радиус бойца: здесь зелёное — скорее боец, чем газ
GAS_RING = 8        # ширина кольца вокруг него, по которому видно, стоит ли он в газе
GAS_AROUND = 0.15   # столько кольца в газе — боец в нём
BUSH_HSV = ((88, 200, 130), (100, 255, 255))    # цвет куста
AROUND_HSV = ((88, 140, 85), (106, 255, 255))   # куст вокруг спрятавшегося бойца полупрозрачный, цвет шире
BUSH_RADIUS = 80   # искать куст не дальше этого (уменьшенный кадр)
IN_BUSH = (8, 18)   # кольцо вокруг бойца: если оно в основном куст — боец спрятался
WIGGLE = (2.0, 3.5)  # раз в столько секунд шевельнуться в кусте, иначе игра выкинет за неактивность
LOG_EVERY = 5.0     # не повторять одно и то же сообщение чаще, чем раз в N секунд
WALL_LOOK = (3, 9)   # стену проверяем на этом расстоянии от бойца по лучу (уменьшенный кадр, ×4 = 12–36 px)
WALL_THIN = 5        # пятна цвета стены тоньше этого — не стены (уменьшенный кадр, блок стены — около 10)
BODY_RADIUS = 6      # радиус самого бойца (уменьшенный кадр)
TEXT_MAX = 0.08      # надписи занимают меньше этой доли экрана
WALL_WEIGHT = 1.5    # насколько хуже направление, которое упирается в стену
TILE = 42            # пикселей в клетке карты: на кадрах она 49 по горизонтали и 37 по вертикали, вверх и вниз лучше не перестрелять
ENGAGE_MARGIN = 50   # врага считать угрозой хотя бы на столько дальше своей атаки
KEEP_SHARE = 0.7     # держаться от врага не дальше этой доли своей атаки, иначе бот отходит туда, откуда не достаёт
FOLLOW_CLOSE = 0.6   # раз пошли к союзнику — идти, пока не подойдём на эту долю follow_distance
ALONE_WAIT = 70.0    # больше ждать союзников незачем: на снимках они возвращались самое долгое за 61 с
ALONE_BUSH = 200     # без союзников куст искать по всему экрану (уменьшенный кадр)
ALONE_WIGGLE = (8.0, 10.0)  # шевельнуться раз в столько секунд: примерно через 12 с без нажатий игра предупреждает, потом отключает
ALONE_TAP = 0.1      # и совсем чуть-чуть, чтобы не выйти из куста
IDLE_REPEAT = 1.0    # игра уже предупредила: шагать сразу и как обычно, но не чаще этого
ALONE_HIT = 0.1      # здоровье упало на эту долю — бота нашли
ALONE_RUN = 3.0      # столько секунд убегать, если нашли
ALLY_CONFIRM = 0.45  # одна вспышка над кустом не означает, что союзник вернулся
HP_MEMORY = 2.0      # сколько секунд помнить здоровье, если его закрыли эффекты
DEFEND_RANGE = 130   # на такой дистанции отстреливаемся даже при восстановлении
FAR_BUSH = 25        # куст по раскладке: сколько клеток карты до него идти самое большее
BUSH_EDGE = 0.2      # спрятался, если стоит в кусте не ближе этого к его краю (клетки): иначе могут быть видны из-за неточности
BUSH_INSIDE = 0.4    # а идти в куст, пока не окажется хотя бы на столько от края: середина узкого куста — это 0.5
HIDE_HOLD = 4.0      # столько секунд верить, что сидит в кусте, если раскладка на время пропала: иначе бот уйдёт из куста из-за вспышки
DEEP_BONUS = 2.0     # насколько клеток пути можно пройти лишнего ради клетки в глубине куста: с краю хуже
DEEP_MAX = 1.5       # глубже этого уже всё равно
FAR_GOAL = 15        # цель за экраном без расстояния (капля союзника): считать её на столько клеток в ту сторону
SCREEN_EDGE = 30     # точка пути считается на экране, если не ближе этого к его краю
KINDS = {0: "пол", WALL: "стена", BUSH: "куст", WATER: "вода", BOX: "ящик"}  # клетки раскладки для лога
MESSAGES = {"gas": "Газ рядом, ухожу", "flee": "Опасно, отступаю", "fight": "Дерусь", "heal": "Восстанавливаю здоровье",
            "loot": "Ломаю ящик", "hide": "Прячусь в кусте", "help": "Помогаю союзнику", "cube": "Подбираю куб силы",
            "follow": "Иду к союзнику", "alone": "Оба союзника пали: сижу в кусте и не стреляю",
            "alone_go": "Оба союзника пали: иду в куст, не стреляю"}


def _unit(v):
    n = np.hypot(*v)
    return np.array(v, float) / n if n > 1e-6 else None


def _dist(p, q):
    return np.hypot(p[0] - q[0], p[1] - q[1])


class Combat:
    def __init__(self, cfg, controls, root, classes=None, brawlers=None):
        self.base = dict(cfg)          # настройки без поправок под бойца
        self.cfg = cfg
        self.classes = classes or {}   # тактика по классу бойца (classes в config.yaml)
        self.brawlers = brawlers or {}  # особенности отдельных бойцов (brawlers в config.yaml)
        self.ctl = controls
        self.brawler = ""
        self.motion = Motion()
        self.sight = Sight(cfg["sight"], root)
        self.locator = Locator([(tuple(cfg["gas"]["hsv_low"]), tuple(cfg["gas"]["hsv_high"]))])  # настоящая раскладка карты
        self.fix = None    # где камера на карте, если карта определилась; иначе видим по цвету
        self.land = None   # что раскладка говорит про экран: маски стен, кустов, воды и того, что за картой
        self.apply_learned({})
        self.grid = None   # координаты пикселей уменьшенного кадра — для подсчётов вокруг бойца
        self.window = None  # окно Ханна для phaseCorrelate, создаётся под размер кадра
        self.speed = 0.0
        self.logged = {}
        self.walls = None   # маска стен уменьшенного кадра с последнего плана
        self.gas_mask = None   # сплошная зона газа уменьшенного кадра или None, если газа не видно
        self.clearance = None  # расстояние до газа от каждого пикселя уменьшенного кадра
        self.bodies = []       # другие бойцы на экране: зелёного не принять за газ
        self.reset()

    def apply_learned(self, colors):
        """Цвета: свои из config.yaml и те, что показал человек (learned.yaml)."""
        def extra(name):
            return [(tuple(lo), tuple(hi)) for lo, hi in colors.get(name, [])]
        walls, gas = self.base["walls"], self.base["gas"]
        bushes = [(tuple(lo), tuple(hi)) for lo, hi in self.base.get("bushes", [])] + extra("bush")
        # Верхние грани коралловых блоков и светлых металлических стен.
        blocks = [((0, 82, 214), (4, 137, 255)), ((177, 82, 214), (179, 137, 255)),
                  ((115, 22, 215), (132, 82, 255))]
        self.walls_hsv = [(tuple(lo), tuple(hi)) for lo, hi in walls["hsv"]] + blocks + extra("wall")
        self.solid_hsv = [(tuple(lo), tuple(hi)) for lo, hi in walls["solid_hsv"]] + extra("solid")
        self.gas_hsv = [(tuple(gas["hsv_low"]), tuple(gas["hsv_high"]))]  # цвет газа не учится: в рамку вокруг дыма попадает пол
        self.bush_hsv = [BUSH_HSV] + bushes
        self.around_hsv = [AROUND_HSV] + bushes
        self.not_hsv = {cls: extra(f"not_{cls}") for cls in ("wall", "solid", "gas", "bush")}  # показано как «это земля»
        self.sight.cube_hsv = [CUBE_HSV] + extra("cube")
        self.shells = PROJECTILES + extra("projectile")
        self.sight.enemy_offset = int(colors.get("enemy_offset", self.sight.cfg["enemy_body_offset"]))

    def without_shown(self, mask, hsv, cls):
        """Убрать из маски цвета, которые человек показал как «это земля, а не стена, куст или газ»."""
        if self.not_hsv[cls]:
            mask[in_ranges(hsv, self.not_hsv[cls]) > 0] = 0
        return mask

    def bush_colour(self, hsv, ranges):
        """Цвет куста. Кнопка супера бывает того же цвета, поэтому под кнопками куст достраивается по соседям."""
        mask = self._fill_hidden(self.without_shown(in_ranges(hsv, ranges), hsv, "bush"), hsv)
        mask[self.outside] = 0
        return mask

    @staticmethod
    def _hidden(hsv):
        """Что закрыто интерфейсом: кнопки игры и тонкие белые и жёлтые надписи."""
        hidden = np.zeros(hsv.shape[:2], np.uint8)
        for x, y, r in HUD_CIRCLES:
            cv2.circle(hidden, (x // SCALE, y // SCALE), r // SCALE, 255, -1)
        light = cv2.inRange(hsv, (0, 0, 190), (180, 60, 255)) | cv2.inRange(hsv, (20, 120, 190), (34, 255, 255))
        thin = cv2.subtract(light, cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
        thin = cv2.dilate(thin, np.ones((3, 3), np.uint8))
        return hidden | thin if cv2.countNonZero(thin) / thin.size <= TEXT_MAX else hidden  # столько надписей не бывает: это вспышка или газ

    @staticmethod
    def _side_votes(full, open_part):
        """Для каждого пикселя: сколько из ближайших открытых пикселей слева и справа закрашено."""
        width = full.shape[1]
        cols = np.arange(width)[None, :]
        rows = np.arange(full.shape[0])[:, None]
        left = np.maximum.accumulate(np.where(open_part, cols, -1), axis=1)
        right = np.minimum.accumulate(np.where(open_part, cols, width)[:, ::-1], axis=1)[:, ::-1]
        return ((left >= 0) & full[rows, left.clip(0)]).astype(np.uint8) + ((right < width) & full[rows, right.clip(max=width - 1)])

    def _fill_hidden(self, mask, hsv):
        """Под интерфейсом цвета не видно, но блоки карты прямые: закрытый пиксель закрашен,
        если хотя бы два из четырёх ближайших открытых по вертикали и горизонтали закрашены."""
        open_part = self._hidden(hsv) == 0
        if open_part.all() or not open_part.any():
            return mask
        fast = arena.fill(mask, open_part)
        if fast is not None:
            return fast
        full = mask > 0
        votes = self._side_votes(full, open_part) + self._side_votes(full.T, open_part.T).T
        return np.where(open_part, mask, (votes >= 2) * (True if mask.dtype == bool else 255)).astype(mask.dtype)

    def set_brawler(self, name, cls):
        """Тактика под бойца: сначала по классу, потом его настоящая дальность атаки, потом поправки для конкретного бойца."""
        self.cfg = dict(self.base)
        self.brawler = name
        piper = ocr.normalize("ПАЙПЕР") in ocr.normalize(name) or name.upper() == "PIPER"
        if piper:
            cls = "marksman"
        self.cfg.update(self.classes.get(cls, self.classes.get("unknown", {})))
        tiles = self._range_of(name)
        if tiles:
            reach = int(tiles * TILE)
            self.cfg["attack_range"] = reach
            self.cfg["engage_range"] = max(self.cfg["engage_range"], reach + ENGAGE_MARGIN)
            self.cfg["keep_distance"] = min(self.cfg["keep_distance"], int(reach * KEEP_SHARE))
        # Базовые стили по классу и личной дальности. Явные настройки бойца имеют приоритет.
        reach = self.cfg["attack_range"]
        if cls in ("marksman", "support", "controller", "artillery", "damage"):
            share = {"marksman": .78, "support": .64, "controller": .56, "artillery": .69, "damage": .48}[cls]
            self.cfg["keep_distance"] = int(share * reach)
        if cls == "marksman" and reach >= 350:
            self.cfg.update(aim=True, projectile_speed=930, reserve=1)
        if piper:
            self.cfg.update(label="Пайпер — снайпер", escape_super=True, attack_range=420,
                            keep_distance=335, engage_range=485, strafe=True, aim=True,
                            retreat_hp=.42, recover_hp=.72, fight_margin=-.08, over_walls=False,
                            reserve=1, projectile_speed=1080, attack_hold=.10, attack_interval=(.51, .59))
        extra = next((v for k, v in self.brawlers.items() if k.upper() in name.upper()), {})
        self.cfg.update(extra)
        notes = f", {extra['note']}" if extra.get("note") else ""
        log(f"Тактика: {self.cfg.get('label', cls)}{notes}, бьёт на {self.cfg['attack_range']} пикселей")

    def _range_of(self, name):
        """Дальность атаки в клетках. Имя с карточки бывает с мусором OCR: тогда ищем его часть, но короткие имена только целиком."""
        ranges = {ocr.normalize(k): v for k, v in self.base.get("ranges", {}).items()}
        norm = ocr.normalize(name)
        if norm in ranges:
            return ranges[norm]
        found = [k for k in ranges if len(k) >= 4 and k in norm]
        return ranges[max(found, key=len)] if found else None

    def reset(self):
        self.motion.reset()
        self.velocities = {}
        self.incoming, self.dodge_until = [], 0.
        self.started, self.frame_delay = None, 0.
        self.counts, self.risks = Counter(), Counter()
        self.last_risk = None
        self.last_frame = None
        self.plan_ms = []
        self.urgent_plans = 0
        self.pressure = (0, False, False)
        self.gas_since = None
        self.ammo_at, self.ammo = -1., None
        self.walls, self.clearance = None, None
        self.shot_mask = None
        self.awaiting_return = False
        self.direction = None
        self.turn_at = 0.0
        self.plan_at = 0.0
        self.mode = None
        self.side, self.side_until = 1, 0.0  # в какую сторону обходить врага и до какого времени
        self.banned = (None, 0.0)            # (направление, до какого времени его не пробовать)
        self.wiggle_at = self.wiggled_at = 0.0
        self.wiggle_back = None  # куда шагнуть, чтобы вернуться после прошлого шевеления
        self.turned_at = 0.0
        self.ref = None  # (время, уменьшенный серый кадр), с которым сравниваем для оценки движения
        self.still_since = self.still_spot = None  # с какого времени и с какой клетки фон стоит
        self.next_tap = {}
        self.last_enemies = (0.0, [])  # (время, враги) — чтобы оценить, куда враг бежит, и стрелять на опережение
        self.gas_dir, self.gas_seen = None, -GAS_MEMORY  # в какой стороне был газ и когда его видели
        self.stuck_modes, self.gas_time = {}, 0.0  # итоги боя: сколько раз упёрлись в каждом режиме, секунд в газе
        self.alone_until = 0.0  # до какого времени считать, что оба союзника пали
        self.ally_since = None
        self.last_hp, self.hp_at, self.healing = 1.0, -HP_MEMORY, False
        self.alone_hp, self.run_until = None, 0.0  # сколько здоровья было в кусте и до какого времени убегать, если нашли
        self.fix, self.land = None, None
        self.settled = False  # дошёл до глубины куста и там сидит
        self.hidden_at = -HIDE_HOLD  # когда по раскладке последний раз сидел в кусте
        self.locator.reset()

    def stop(self):
        self.ctl.release_all()
        if self.mode is not None:
            title = self.locator.last_lock or "не определилась"
            log(f"За бой: упирался {sum(self.stuck_modes.values())} раз {self.stuck_modes}, в газе около {self.gas_time:.0f} с, "
                f"карта {title}, камера известна {self.locator.share(time.monotonic()):.0%} боя")
        self.reset()

    def step(self, frame, captured_at=None):
        now = time.monotonic()
        if captured_at is not None:
            if now - captured_at > .30:
                self.ctl.release_all()
                self.direction, self.plan_at = None, 0.
                self.motion.reset()
                return
            if captured_at == self.last_frame:
                return
            self.last_frame = captured_at
        self.started = self.started or now
        self.counts["frames"] += 1
        small = cv2.resize(frame, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
        # До привязки карты поиск по стенам не требует позиции игрока.
        # Завершаем задачу до любого чтения или сброса состояния Locator.
        search = not self.locator.layout and not self.awaiting_return and now >= self.locator.next_at
        if search:
            pending = MAP_POOL.submit(self.locator.update, small, now)
            try:
                view = self.sight.look(frame)
            finally:
                self.fix = pending.result()
        else:
            view = self.sight.look(frame)
        # Таймер исчезает и при переходе к наблюдению за победителем.
        if self.awaiting_return and not view.respawn and view.me is None:
            return
        if view.respawn and not self.awaiting_return:
            self.counts["respawns"] += 1
            if self.last_risk and now - self.last_risk[0] < 2.5:
                self.risks.update(self.last_risk[1])
            self.last_risk = None
        self.awaiting_return = view.respawn
        if view.respawn:
            self.ammo_at, self.ammo = -1., None
            self.motion.reset()
            self.velocities.clear()
            self.incoming, self.dodge_until = [], 0.
            self.pressure = (0, False, False)
            self.gas_since = None
            self.locator.respawning()
            self.fix = None
            self.ctl.release_all()
            self.direction, self.ref, self.still_since = None, None, None
            self.alone_until, self.ally_since = 0.0, None
            self.last_hp, self.hp_at, self.healing = 1.0, -HP_MEMORY, False
            self.last_enemies, self.plan_at = (0.0, []), 0.0
            self.gas_dir, self.hidden_at = None, -HIDE_HOLD
            self.mode = "respawn"
            self._log("respawn", "Жду возвращения", now)
            return
        self._watch_team(view, now)
        if self.cfg.get("reserve"):
            if view.ammo is not None:
                self.ammo_at, self.ammo = now, view.ammo
            elif now - self.ammo_at < .45:
                view.ammo = self.ammo
        hp = self._health(view.hp, now)
        if not search:
            self.fix = self.locator.update(small, now, view.me)
        self.incoming = self.motion.update(small, view, captured_at or now, self.shells)
        if view.lag:  # плохая связь: картинка стоит, хотя боец не упёрся, поворачивать незачем
            self.still_since = None
        stuck = self.direction is not None and not view.lag and self._stuck(small, now, view.me)
        if stuck:
            self.banned = (self.direction, now + BAN_TIME)
        if stuck and view.me:  # если бойца не видно, он погиб: камера стоит, но в стену он не упирался
            self.stuck_modes[self.mode] = self.stuck_modes.get(self.mode, 0) + 1
            self._log_bump(view.me, now)
        me = view.me or CENTER
        if self._replan_due(view, now, stuck):
            # Замер до отправки команды. Ожидание джойстика не относится к расчёту.
            self.move_at_ns = None
            start_ns = perf_counter_ns()
            self._plan(small, view, me, hp, stuck, now)
            self.plan_ms.append(((self.move_at_ns or perf_counter_ns()) - start_ns) / 1e6)
        if view.me is not None:
            risks = []
            if view.ammo == 0:
                risks.append("без патронов")
            if self.mode == "gas":
                risks.append("рядом газ")
            if self.incoming:
                risks.append("летит снаряд")
            if sum(_dist(e, me) < 370 for e in view.enemies) > 1 + len(view.mates):
                risks.append("численное меньшинство")
            if stuck:
                risks.append("упёрся в стену")
            self.last_risk = now, risks
            self.frame_delay = min(.18, max(0., time.monotonic() - (captured_at or now)) + .035)
            if not view.lag and (captured_at is None or time.monotonic() - captured_at < .30):
                self._shoot(view, me, now)
            else:
                self.last_enemies = (now, [])
        else:
            self.last_enemies = (now, [])
        warned = view.idle and now - self.wiggled_at >= IDLE_REPEAT
        if self.direction is None and (now >= self.wiggle_at or warned):  # стоим (в кусте или у ящика) — шевельнуться
            # шаг туда и в следующий раз обратно, чтобы не выйти из куста
            if self.wiggle_back:
                key, self.wiggle_back = self.wiggle_back, None
            else:
                key = random.choice(list(UNIT))
                self.wiggle_back = OPPOSITE[key]
            quiet = now < self.alone_until and not warned
            self.ctl.tap(key, ALONE_TAP if quiet else 0.2)
            self.wiggled_at = now
            self.wiggle_at = now + random.uniform(*(ALONE_WIGGLE if now < self.alone_until else WIGGLE))

    def _replan_due(self, view, now, stuck):
        """Новая угроза меняет движение на текущем кадре, без ожидания таймера."""
        count = 0
        close = False
        if view.me is not None and not view.lag:
            reach = self.cfg["engage_range"]
            for enemy in view.enemies:
                distance = _dist(enemy, view.me)
                count += int(distance <= reach)
                close |= bool(distance <= DEFEND_RANGE)
        empty = view.ammo == 0
        old_count, was_close, was_empty = self.pressure
        urgent = (count > old_count or (close and not was_close)
                  or (count and empty and not was_empty))
        # Не прерывать уже начатое уклонение из-за изменения состава врагов.
        if not stuck and not self.incoming and now < self.plan_at:
            if not urgent or now < self.dodge_until:
                return False
            self.urgent_plans += 1
        self.pressure = count, close, empty
        interval = self.cfg["replan"]
        if count or (view.enemies and self.cfg.get("projectile_speed")):
            interval = min(interval, .11)
        self.plan_at = now + interval
        return True

    def _health(self, hp, now):
        """После отступления не возвращаться в бой от одного тика лечения или пропавшей полоски."""
        if hp is not None:
            self.last_hp, self.hp_at = hp, now
        elif now - self.hp_at > HP_MEMORY:
            self.last_hp = 1.0
        threshold = self.cfg["retreat_hp"]
        if self.healing:
            threshold = max(threshold, self.cfg.get("recover_hp", 0.6))
        healing = self.last_hp < threshold
        if healing != self.healing:
            self.healing = healing
            self.plan_at = 0.0
        return self.last_hp

    def _watch_team(self, view, now):
        """Оба союзника пали — об этом пишет игра. Вернулись — их снова видно, или у края зелёная капля:
        только что вернувшийся союзник здоров, а жёлтой бывает и рамка вокруг ящика."""
        if self.locator.mode in ("solo", "duo"):
            return
        if view.mates_down:
            if now >= self.alone_until:
                self.alone_hp, self.run_until = None, 0.0
                self.wiggle_at = now + random.uniform(*ALONE_WIGGLE)
                self.plan_at = 0.0
            self.ally_since = None
            self.alone_until = now + ALONE_WAIT
        elif now < self.alone_until and (view.mates or any(m[2] >= MARKER_FULL for m in view.markers)):
            if self.ally_since is None:
                self.ally_since = now
            elif now - self.ally_since >= ALLY_CONFIRM:
                self.alone_until, self.plan_at = 0.0, 0.0
        else:
            self.ally_since = None

    def _found(self, view, now):
        """Здоровье падает — бота нашли и сидеть дальше незачем."""
        if view.hp is not None:
            if self.alone_hp is None or view.hp > self.alone_hp:
                self.alone_hp = view.hp
            elif view.hp < self.alone_hp - ALONE_HIT:
                self.alone_hp = view.hp
                self.run_until = now + ALONE_RUN
        return now < self.run_until

    def _landing(self, me, enemies):
        """Для прыжка Пайпер проверяем зону приземления, через стены прыгать можно."""
        if self.clearance is None or self.walls is None:
            return None
        scores = []
        for direction in DIRECTIONS:
            vector = VECTORS[direction]
            points = [tuple(me + vector * radius) for radius in (220, 260, 300)]
            if not all(self._on_screen(p) for p in points):
                continue
            safe = True
            for x, y in points:
                i, j = int(y / SCALE), int(x / SCALE)
                zone = np.s_[i-4:i+5, j-4:j+5]
                if (self.walls[zone].any() or self.outside[zone].any() or self.clearance[zone].min() < GAS_NEAR
                        or (self.land and self.land.water[zone].any())):
                    safe = False
                    break
            if safe:
                gap = min(nearest(enemies, p)[1] for p in points)
                if gap > 190:
                    scores.append((gap, points[1]))
        return max(scores)[1] if scores else None

    def _shoot(self, view, me, now):
        """Стрелять только по цели в радиусе, без стены на пути и если есть патроны.
        Атака и супер — с прицелом мышью (на опережение), гаджет и гиперзаряд — нажатием."""
        previous_at, previous = self.last_enemies
        lead = self._lead(view.enemies, now, me)
        if now < self.alone_until:  # союзников нет: выстрел выдаст куст
            return
        enemy, dist = nearest(view.enemies, me)
        closest = dist
        escape = self.cfg.get("escape_super")
        if (escape and "super" in view.ready and dist < 155 and self.ctl.has("aim_super")
                and now >= self.next_tap.get("super", 0) and self._clear_shot(me, enemy)
                and (dist < 115 or self.healing or view.ammo == 0 or len(view.enemies) > 1)):
            landing = self._landing(me, view.enemies)
            if landing:
                self.ctl.aim("super", me, landing, .12)
                self.counts["super"] += 1
                self.next_tap["super"] = now + 1.6
                self.next_tap["attack"] = now + 1.0
                return
        if self.healing and dist > DEFEND_RANGE:
            return  # не сбивать регенерацию дальним выстрелом или атакой ящика
        manual = self.cfg["aim"] and self.ctl.has("aim_attack")
        if manual:
            # Автоприцел выбирает сам, а мышью можно добить другого врага в прямой видимости.
            reach = min(DEFEND_RANGE, self.cfg["attack_range"]) if self.healing else self.cfg["attack_range"]
            visible = [e for e in view.enemies if _dist(me, e) <= reach and self._clear_shot(me, e)]
            if self.cfg.get("escape_super"):
                visible = [e for e in visible if 0 < e[1] < 720]
                if not visible:
                    enemy = None
            if visible:
                def priority(e):
                    d = _dist(me, e)
                    return (d >= 105, e[2] > .24, .6 * e[2] + .4 * d / reach)
                enemy = min(visible, key=priority)
                dist = _dist(me, enemy)
        if enemy is not None and dist <= self.cfg["attack_range"] and self._clear_shot(me, enemy):
            # На стыке эффектов и своего бойца иногда виден обрывок шкалы.
            # Для такой цели и целей за краем кадра ждём повторного обнаружения.
            if (dist < DEFEND_RANGE and enemy[2] < 0.15) or enemy[1] >= 720:
                if now - previous_at > 0.35 or nearest(previous, enemy)[1] > 80:
                    return
            target, actions = enemy, self.cfg["intervals"].items()
            if "super" in view.ready:
                actions = sorted(actions, key=lambda item: item[0] != "super")
        else:
            if self.mode != "loot" or dist <= self.cfg["engage_range"]:
                return
            box, box_dist = nearest([b for b in view.boxes if self._gas_ok(b, me, now)], me)
            if box_dist > self.cfg["attack_range"] or not self._clear_shot(me, box):
                return
            if view.ammo is not None and view.ammo < 2:
                return  # последний патрон бережём для бойцов
            target, actions = box, [("attack", self.cfg["intervals"]["attack"])]  # супер и гаджеты — для бойцов
        dx, dy = lead.get(id(target), (0, 0))
        aim = (target[0] + dx, target[1] + dy)
        if manual and (_dist(me, aim) > self.cfg["attack_range"] or not self._clear_shot(me, aim)):
            if self.cfg.get("projectile_speed") and dist > DEFEND_RANGE and (dx or dy):
                return  # цель уходит за стену или из радиуса
            aim = target[:2]
        for action, (lo, hi) in actions:
            if escape and (action == "super" or (action == "gadget" and closest > 145)):
                continue
            if action == "hypercharge" and escape and closest > 175:
                continue
            if action != "attack" and action not in view.ready:
                continue
            if not self.ctl.has(action) or now < self.next_tap.get(action, 0):
                continue
            if action == "attack" and self.cfg.get("attack_interval"):
                lo, hi = self.cfg["attack_interval"]  # у бойца свой темп атаки (Амбер)
            if action == "attack" and view.ammo == 0:
                continue
            if (action == "attack" and self.cfg.get("reserve") and view.ammo == 1
                    and dist > DEFEND_RANGE and len(target) >= 3 and target[2] > .24):
                continue
            if action in ("attack", "super") and manual:
                if not self.ctl.has("aim_" + action):
                    continue
                hold = self.cfg.get("attack_hold", 0.12) if action == "attack" else 0.12
                self.ctl.aim(action, me, aim, hold)
                if action == "attack" and (abs(dx) + abs(dy) > 3):
                    self.counts["lead"] += 1
            else:
                self.ctl.tap(action)
            self.counts[action] += 1
            self.next_tap[action] = now + random.uniform(lo, hi)
            if action == "super":
                # Не совмещаем нажатие ульты с обычным выстрелом.
                self.next_tap["attack"] = max(self.next_tap.get("attack", 0), now + 0.20)
                return
            if escape:
                return  # новое решение после свежего кадра

    def _lead(self, enemies, now, me=CENTER):
        """Опережение для каждого врага: куда он сместится, пока летит снаряд (по движению между кадрами)."""
        t0, before = self.last_enemies
        self.last_enemies = (now, enemies)
        lead, self.velocities = predict(enemies, before, self.velocities, now - t0,
                                        self.motion.shift, me, self.cfg, self.frame_delay)
        return lead

    def _clear_shot(self, me, target):
        """Нет ли стены между бойцом и целью. Метатели стреляют через стены."""
        if self.cfg.get("over_walls"):
            return True
        if self.fix:
            return self.fix.clear_line(self.fix.to_cell(me), self.fix.to_cell(target))
        if self.walls is None:
            return True
        x0, y0, x1, y1 = me[0] / SCALE, me[1] / SCALE, target[0] / SCALE, target[1] / SCALE
        n = int(max(abs(x1 - x0), abs(y1 - y0)))
        if n < 6:
            return True
        mask = self.shot_mask if self.shot_mask is not None else self.walls
        h, w = mask.shape
        # концы отрезка не считаем: сам боец и цель стоят рядом со стенами, а верх стены рисуется выше её основания
        pts = [(round(x0 + (x1 - x0) * k / n), round(y0 + (y1 - y0) * k / n)) for k in range(3, n - 2)]
        hits = run = 0
        for x, y in pts:
            if mask[min(max(y, 0), h - 1), min(max(x, 0), w - 1)]:
                hits += 1
                run += 1
                if run >= 4:
                    return False
            else:
                run = 0
        return hits / max(len(pts), 1) < self.cfg["walls"]["block_share"]

    def _plan(self, small, view, me, hp, stuck, now):
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        self.land = self.fix.land(hsv.shape[:2], SCALE) if self.fix else None
        self._prepare_grid(hsv.shape[:2], me)
        self.bodies = [p[:2] for p in view.enemies + view.mates]
        self._gas(hsv, now)
        self.walls = self._wall_mask(hsv)
        self.shot_mask = None
        if self.cfg.get("projectile_speed") and not self.fix:
            # Крышка блока выше основания, пуля задевает и угол стены.
            self.shot_mask = cv2.dilate(self.walls.astype(np.uint8), np.ones((10, 5), np.uint8), anchor=(2, 8))
        blocked = self._blocked_directions()
        small_me = (me[0] / SCALE, me[1] / SCALE)
        here = self._clearance_at(small_me)
        danger = self._gas_danger(small_me, here)
        in_gas = here < GAS_INSIDE
        if in_gas and view.me:  # бойца не видно — он погиб и ждёт возвращения, камера просто стоит в газе
            if self.gas_since is not None:
                self.gas_time += min(max(now - self.gas_since, 0.), .5)
            self._log("in_gas", "Стою в газе, выхожу", now)
        self.gas_since = now if in_gas and view.me else None
        near_gas = here < (GAS_CLEAR if self.mode == "gas" else GAS_NEAR)
        goal = None  # точка, куда идти (кадр 1280x720); want — направление, если точки нет
        threats = [e for e in view.enemies if _dist(e, me) <= self.cfg["engage_range"]]
        if self.cfg.get("escape_super"):
            # Укрытие даёт время перезарядиться. Дальние цели за стеной не окружают нас.
            exposed = [e for e in threats if _dist(e, me) < 175 or self._clear_shot(me, e)]
            if exposed:
                threats = exposed
        box, box_dist = nearest([b for b in view.boxes if self._gas_ok(b, me, now)], me)
        # кубы, возле которых нет врагов и газа: за кубом у врага под носом не идём
        safe_cubes = [c for c in view.cubes if nearest(view.enemies, c)[1] > self.cfg["cube_enemy_gap"]
                      and self._gas_ok(c, me, now)]
        cube, cube_dist = nearest(safe_cubes, me)
        mate, mate_dist = nearest([m for m in view.mates if self._gas_ok(m, me, now)], me)
        marker = nearest([m for m in view.markers if self._gas_ok(m, me, now)], me)[0]
        follow = self.cfg["follow_distance"] * (FOLLOW_CLOSE if self.mode == "follow" else 1)
        alone = now < self.alone_until
        # союзники рядом дерутся вместе с ботом: втроём можно лезть на двоих
        allies = 1 + sum(_dist(m, me) <= self.cfg["team_range"] for m in view.mates)
        # враг рядом с союзником — союзник дерётся, надо помочь
        mate_fight = [e for e in view.enemies if self._gas_ok(e, me, now)
                      and any(_dist(e, m) <= self.cfg["engage_range"] for m in view.mates)]
        want = None  # куда идти; "stop" — стоять

        if in_gas or (near_gas and (alone or self.healing or not threats)):
            mode = "gas"
        elif alone:
            found = self._found(view, now)
            hidden, bush = self._bush(hsv, now, ALONE_BUSH)
            if threats and (found or (not hidden and bush is None)):  # раскрыли или прятаться негде — уходить, но не стрелять
                mode = "flee"
            elif hidden:
                mode, want = "alone", "stop"
            elif bush is not None:
                mode, goal = "alone_go", bush
            else:
                mode = "roam"
        elif threats:
            enemy, dist = nearest(threats, me)
            to_enemy = _unit((enemy[0] - me[0], enemy[1] - me[1]))
            stronger = hp >= enemy[2] + self.cfg["fight_margin"] or allies > 1
            brave = len(threats) <= allies and not self.healing and stronger and view.ammo != 0
            if self.cfg.get("escape_super"):
                brave = brave and dist >= 195 and (view.ammo != 1 or enemy[2] <= .24)
            if not brave:
                mode = "flee"
            elif to_enemy is None:
                mode, want = "fight", "stop"
            elif self.cfg.get("escape_super") and dist < self.cfg["keep_distance"]:
                mode, want = "fight", -to_enemy
            elif self.cfg.get("escape_super") and not self._clear_shot(me, enemy):
                mode, want = "fight", np.array([-to_enemy[1], to_enemy[0]]) * self.side
            elif dist > self.cfg["attack_range"] or not self._clear_shot(me, enemy):
                mode, goal = "fight", enemy
            elif dist < self.cfg["keep_distance"]:
                mode, want = "fight", -to_enemy
            elif self.cfg["strafe"]:
                if now >= self.side_until:
                    self.side, self.side_until = random.choice((-1, 1)), now + random.uniform(1.5, 3.0)
                mode, want = "fight", np.array([-to_enemy[1], to_enemy[0]]) * self.side
            else:
                mode, goal = "fight", enemy  # ближний бой: держаться вплотную
        elif self.healing:
            hidden, bush = self._bush(hsv, now) if self.cfg["hide"] else (False, None)
            if hidden or bush is None:
                mode, want = "heal", "stop"
            else:
                mode, goal = "heal", bush
        elif mate_fight and view.ammo != 0 and len(mate_fight) <= allies:
            mode, goal = "help", nearest(mate_fight, me)[0]
        elif cube is not None and cube_dist <= self.cfg["cube_range"]:
            # куб силы на земле — подобрать: каждый куб добавляет здоровья и урона до конца матча
            mode, goal = "cube", cube
        elif mate is not None and mate_dist > follow:
            mode, goal = "follow", mate  # не отрываться от команды
        elif mate is None and marker is not None:
            mode, goal = "follow", self._beyond(marker, me)  # союзник за экраном: капля стоит на краю в его стороне
        elif box is not None and box_dist <= self.cfg["loot_range"]:
            # ящик рядом — подойти на дистанцию удара и стоять бить (кубы силы делают сильнее)
            mode = "loot"
            if box_dist > self.cfg["attack_range"] * 0.7 or not self._clear_shot(me, box):
                goal = box
            else:
                want = "stop"
        else:
            # мирное время: никто не угрожает — сидеть в кусте (враги не видят, здоровье восстанавливается)
            hidden, bush = self._bush(hsv, now, near=mate) if self.cfg["hide"] else (False, None)
            if hidden:
                mode, want = "hide", "stop"
            elif bush is not None:
                mode, goal = "hide", bush
            else:
                mode = "roam"

        if mode != self.mode:
            if mode in MESSAGES:
                self._log(mode, MESSAGES[mode] + (f" (здоровье {hp:.0%})" if mode == "flee" else ""), now)
            self.mode = mode

        dodge = self.incoming and not near_gas and view.me and self.cfg.get("dodge", True)
        needs_route = goal is not None or mode in ("flee", "gas") or (want is not None and not isinstance(want, str))
        if dodge or needs_route:
            obstacles = self.walls | self.outside | self._solid_mask(hsv)
            if self.land:
                obstacles |= self.land.water
        if dodge:
            options = []
            allowed = self._allowed(now)
            for i, d in enumerate(DIRECTIONS):
                if blocked[i] or danger[i] > .01 or d not in allowed:
                    continue
                vx, vy = VECTORS[d]
                destination = self._dodge_path(obstacles, small_me, vx, vy)
                if destination is None:
                    continue
                x, y = destination
                score = dodge_score((vx, vy), self.incoming)
                if d == self.direction:
                    score += .045
                if threats:
                    score += min(nearest(threats, (x * SCALE, y * SCALE))[1], 300) / 3000
                options.append((score, d))
            if options:
                _, best = max(options)
                if now >= self.dodge_until:
                    self.counts["dodge"] += 1
                    self._log("dodge", "Уклоняюсь от снаряда", now)
                if best != self.direction:
                    self._go(best, now)
                self.dodge_until = self.plan_at = now + .15
                return
        if mode == "gas":
            want = self._escape(obstacles, small_me, here, now)
            if want is None:  # дальше от газа отсюда не уйти
                want = "stop"
        elif needs_route:
            # путь в обход стен и подальше от газа; если уже стоим ближе к газу — хотя бы не приближаться к нему
            avoid = None
            if self.gas_mask is not None:
                avoid = self.clearance < min(GAS_MARGIN if threats else GAS_NEAR, here - 1)
            router = Router(build_grid(obstacles, avoid))

        options = self._allowed(now)
        if isinstance(want, str):
            if self.direction is not None:
                self.direction = None
                self.move_at_ns = perf_counter_ns()
                self.ctl.hold(())
            return
        if goal is not None:
            step = self._waypoint(me, goal)
            want = router.to_point(small_me, (step[0] / SCALE, step[1] / SCALE))
            if want is None and _dist(me, goal) < 2 * TILE:
                want = _unit((goal[0] - me[0], goal[1] - me[1]))
        elif mode == "flee":
            enemies = [(e[0] / SCALE, e[1] / SCALE) for e in threats]
            want = router.retreat(small_me, enemies, self.clearance, GAS_NEAR)
        elif want is not None and mode != "gas":
            want = router.along(small_me, want)
        if want is None:  # бродим: держим направление, пока не пора сменить, не упёрлись и оно не ведёт к газу
            memory = self._gas_memory(now)
            calm = lambda d: danger[DIRECTIONS.index(d)] < 0.05 and not blocked[DIRECTIONS.index(d)]
            away = lambda d: memory is None or VECTORS[d] @ memory <= 0
            if self.direction is None or stuck or now >= self.turn_at \
                    or not calm(self.direction) or not away(self.direction):
                others = [d for d in options if d != self.direction]
                quiet = [d for d in others if calm(d)]
                self._go(random.choice([d for d in quiet if away(d)] or quiet or others), now)
            return
        # к цели, но в обход стен и газа: направление, упирающееся в стену, сильно хуже соседнего
        best = max(options, key=lambda d: VECTORS[d] @ want - GAS_WEIGHT * danger[DIRECTIONS.index(d)]
                   - WALL_WEIGHT * blocked[DIRECTIONS.index(d)])
        if best != self.direction:
            # таранщик (Болт) разгоняется по прямой, а резкий поворот сбрасывает скорость:
            # меняем направление не чаще раза в charge_turn секунд, если только не упёрлись
            turn = self.cfg.get("charge_turn", 0)
            if turn and mode not in ("gas", "flee") and self.direction and not stuck and now - self.turned_at < turn \
                    and not blocked[DIRECTIONS.index(self.direction)]:
                return
            self._go(best, now)
            self.turned_at = now

    def _dodge_path(self, obstacles, me, vx, vy):
        """Проверяем и сам коридор уклонения, а не только свободную точку в конце."""
        h, w = obstacles.shape
        for step in (4, 6, 8, 10):
            x, y = round(me[0] + vx * step), round(me[1] + vy * step)
            if not (2 <= x < w-2 and 2 <= y < h-2):
                return None
            if obstacles[y-2:y+3, x-2:x+3].any() or self.clearance[y, x] < GAS_MARGIN:
                return None
        return x, y

    def _go(self, direction, now):
        self.direction = direction
        self.move_at_ns = perf_counter_ns()
        self.ctl.hold(direction)
        self.turn_at = now + random.uniform(*self.cfg["direction_hold"])
        self.still_since = None

    def _allowed(self, now):
        banned, until = self.banned
        return [d for d in DIRECTIONS if d != banned or now >= until]

    def _log(self, key, msg, now):
        if now - self.logged.get(key, -LOG_EVERY) >= LOG_EVERY:
            log(msg)
            self.logged[key] = now

    def _prepare_grid(self, shape, me):
        """Смещение и расстояние от бойца до каждого пикселя уменьшенного кадра."""
        if self.grid is None or self.grid.shape[1:] != shape:
            self.grid = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
            self.me = None
        # В центре карты камера следует за игроком. Координаты можно
        # переиспользовать, но границы, стены и газ проверяем заново.
        if self.me != tuple(me):
            ys, xs = self.grid
            self.me = tuple(me)
            self.dx, self.dy = xs - me[0] / SCALE, ys - me[1] / SCALE
            self.dist = cv2.magnitude(self.dx, self.dy)
        self.outside = self.land.outside if self.land else off_map(shape, me, SCALE)  # за картой: там ничего нет и туда не пройти

    def _wall_mask(self, hsv):
        """Стены: по раскладке, если карта определилась, иначе цвет из config.yaml,
        без мелких пятен (мусор на земле, одежда бойцов) и интерфейса по краям."""
        if self.land:
            walls = self.land.walls.copy()
            walls[self.dist < BODY_RADIUS] = False  # под самим бойцом стены быть не может
            return walls
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.walls_hsv:
            part = cv2.inRange(hsv, lo, hi)
            if cv2.countNonZero(part) / part.size <= self.cfg["walls"]["max_share"]:  # иначе на этой карте этот цвет совпал с землёй
                mask |= part
        mask = self.without_shown(mask, hsv, "wall")
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # тени и узор на блоках
        # тонкое — не стены, а рамки полосок здоровья и детали бойцов: иначе они перекрывают узкие проходы
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((WALL_THIN, WALL_THIN), np.uint8))
        mask[self.dist < BODY_RADIUS] = 0  # под самим бойцом стены быть не может
        for x, y, r in HUD_CIRCLES:  # джойстик и кнопки поверх карты — не стены
            cv2.circle(mask, (x // SCALE, y // SCALE), r // SCALE, 0, -1)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        keep = stats[:, cv2.CC_STAT_AREA] >= self.cfg["walls"]["min_area"]
        keep[0] = False
        walls = keep[labels]
        if walls.mean() > self.cfg["walls"]["max_share"]:  # на карте другой расцветки цвет совпал с землёй
            walls[:] = False
            return walls
        walls = self._fill_hidden(walls, hsv)
        walls[self.dist < BODY_RADIUS] = False  # под самим бойцом стены быть не может
        walls[self.outside] = False
        return walls

    def _solid_mask(self, hsv):
        """Прочие препятствия: оранжевые конусы и ящики. Рядом с бойцом не считаем: там его патроны.
        Если карта определилась, ящики известны из раскладки, а цвет только мешает: того же цвета вспышки и круги суперударов."""
        if self.land:
            mask = self.land.boxes.copy()
            mask[self.dist < 18] = False
            return mask
        mask = self.without_shown(in_ranges(hsv, self.solid_hsv), hsv, "solid")
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        mask[self.dist < 18] = False
        mask[self.outside] = False
        return mask

    def _blocked_directions(self):
        """Для каждого из 8 направлений: есть ли стена вплотную по пути (лучи в уменьшенном кадре)."""
        h, w = self.walls.shape
        cx, cy = -self.dx[0, 0], -self.dy[0, 0]  # где боец в уменьшенном кадре
        blocked = np.zeros(8, bool)
        for i, d in enumerate(DIRECTIONS):
            vx, vy = VECTORS[d]
            for r in range(WALL_LOOK[0], WALL_LOOK[1]):
                x, y = int(cx + vx * r), int(cy + vy * r)
                if not (0 <= x < w and 0 <= y < h):
                    break
                if self.walls[y, x] or self.outside[y, x] or (self.land and self.land.water[y, x]):
                    blocked[i] = True
                    break
        return blocked

    def _gas(self, hsv, now):
        """Находит газ: сплошная зона (self.gas_mask), расстояние до неё от каждого пикселя (self.clearance)
        и в какой она стороне от бойца (ближний газ важнее дальнего)."""
        mask = self.without_shown(in_ranges(hsv, self.gas_hsv), hsv, "gas")
        # зелёный боец того же цвета, что газ: тела бойцов не считаем
        body = self.dist < GAS_BODY
        mask[body] = 0
        for x, y in self.bodies:
            cv2.circle(mask, (int(x / SCALE), int(y / SCALE)), GAS_BODY, 0, -1)
        self.gas_mask = None
        self.clearance = np.full(hsv.shape[:2], GAS_FAR, np.float32)
        if cv2.countNonZero(mask) / mask.size < self.cfg["gas"]["min_share"]:
            return
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GAS_CLOSE, GAS_CLOSE))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        keep = stats[:, cv2.CC_STAT_AREA] >= GAS_MIN_AREA
        keep[0] = False
        if not keep.any():
            return
        zone = keep[labels]
        ring = (self.dist >= GAS_BODY) & (self.dist < GAS_BODY + GAS_RING)
        if zone[ring].mean() >= GAS_AROUND:  # газ кругом — значит, боец стоит в нём, хотя под телом его и не видно
            zone = zone | body
        self.gas_mask = zone
        self.clearance = cv2.distanceTransform((~zone).astype(np.uint8), cv2.DIST_L2, 3)
        if self.dist[zone].min() < GAS_INSIDE:  # внутри газа сторону не определить: помним ту, что была снаружи
            return
        weight = 1 / (self.dist[zone] + 10) ** 2
        direction = _unit(((self.dx[zone] * weight).sum(), (self.dy[zone] * weight).sum()))
        if direction is not None:
            self.gas_dir, self.gas_seen = direction, now

    def _escape(self, obstacles, me, here, now):
        """Куда уходить от газа: сначала с запасом, а если так к безопасному месту не выйти (узкий проход вдоль газа) —
        вплотную к нему. Сквозь газ путь ведёт, только если боец уже в нём. Единичный вектор или None — дальше не уйти."""
        clearance = np.minimum(self.clearance, GAS_SAFE)
        memory = self._gas_memory(now)
        heading = None if memory is None else -memory
        first = None
        for i, limit in enumerate((GAS_MARGIN, 1)):
            router = Router(build_grid(obstacles, self.clearance < min(limit, here - 1)))
            want, reached = router.escape(me, clearance, heading)
            if i == 0:
                first = want
            if reached >= GAS_NEAR:
                return want
        return first

    def _clearance_at(self, point):
        """Расстояние до газа в точке уменьшенного кадра."""
        h, w = self.clearance.shape
        return float(self.clearance[min(max(int(point[1]), 0), h - 1), min(max(int(point[0]), 0), w - 1)])

    def _gas_danger(self, me, here):
        """Для каждого из 8 направлений: 0 — не ведёт к газу или газ далеко, 1 — прямо в него и он вплотную."""
        danger = np.zeros(8)
        if self.gas_mask is None:
            return danger
        h, w = self.clearance.shape
        for i, d in enumerate(DIRECTIONS):
            x, y = int(me[0] + VECTORS[d][0] * GAS_STEP), int(me[1] + VECTORS[d][1] * GAS_STEP)
            if 0 <= x < w and 0 <= y < h:
                ahead = float(self.clearance[y, x])
                closer = (here - ahead) / GAS_STEP
                danger[i] = max(closer, 0) * min(max((GAS_NEAR - ahead) / (GAS_NEAR - GAS_MARGIN), 0), 1)
        return danger

    def _gas_memory(self, now):
        """В какой стороне газ, если видели его недавно, иначе None."""
        return self.gas_dir if now - self.gas_seen <= GAS_MEMORY else None

    def _gas_ok(self, point, me, now):
        """Можно ли спокойно идти к точке (кадр 1280x720): она далеко от газа и не там, где он только что был."""
        if self._clearance_at((point[0] / SCALE, point[1] / SCALE)) < GAS_CLEAR:
            return False
        memory = None if self.gas_mask is not None else self._gas_memory(now)
        if memory is None:
            return True
        to_point = _unit((point[0] - me[0], point[1] - me[1]))
        return to_point is None or to_point @ memory < 0.5

    def _bush(self, hsv, now, radius=BUSH_RADIUS, near=None):
        """(спрятался ли боец в кусте, точка в ближайшем кусте без газа или None). radius — насколько далеко искать,
        near — союзник, от которого не отходить. Куст вокруг спрятавшегося бойца становится полупрозрачным,
        поэтому для «спрятался» цвет шире."""
        if self.fix:
            return self._bush_by_map(now, near)
        if now - self.hidden_at < HIDE_HOLD:
            return True, None
        around = self.bush_colour(hsv, self.around_hsv) > 0
        ring =(self.dist >= IN_BUSH[0]) & (self.dist <= IN_BUSH[1])
        if around[ring].mean() > 0.5:
            return True, None
        # идём не к краю куста, а внутрь: точки, вокруг которых тоже куст
        bush = self.bush_colour(hsv, self.bush_hsv)
        bush[self._solid_mask(hsv)] = 0  # вода бывает того же цвета, что кусты другой палитры, а в неё не зайти
        bush = cv2.erode(bush, np.ones((5, 5), np.uint8)) > 0
        bush &= self.dist <= radius
        if near is not None:
            ys, xs = self.grid
            bush &= np.hypot(xs * SCALE - near[0], ys * SCALE - near[1]) <= self.cfg["follow_distance"]
        bush &= self.clearance >= GAS_CLEAR  # не прятаться у газа
        memory = None if self.gas_mask is not None else self._gas_memory(now)
        if memory is not None:  # и в той стороне, откуда он только что ушёл с экрана
            bush &= self.dx * memory[0] + self.dy * memory[1] < 0.5 * self.dist
        if not bush.any():
            return False, None
        y, x = np.unravel_index(np.argmin(np.where(bush, self.dist, np.inf)), bush.shape)
        return False, (int(x) * SCALE, int(y) * SCALE)

    def _bush_by_map(self, now, near):
        """То же по раскладке: спрятался тот, кто стоит внутри клетки куста, и цвет тут не нужен. Куст ищем по всей карте,
        в том числе за экраном, а идём вглубь: с края куста могут увидеть."""
        fix, me = self.fix, self.me
        here = fix.to_cell(me)
        depth = fix.bush_depth()
        size = depth.shape[0]
        where = min(max(int(here[1] * size / 60), 0), size - 1), min(max(int(here[0] * size / 60), 0), size - 1)
        # по пути не останавливаемся на краю, но и дошедшего не гоним из-за шага в сторону; упёрся в кусте — значит, дальше нельзя
        if depth[where] >= (BUSH_EDGE if self.settled or self.still_since is not None else BUSH_INSIDE):
            self.settled, self.hidden_at = True, now
            return True, None
        self.settled = False

        def allowed(x, y):
            point = fix.to_screen((x + 0.5, y + 0.5))
            if near is not None and _dist(point, near) > self.cfg["follow_distance"]:
                return False
            return np.hypot(x - here[0], y - here[1]) <= FAR_BUSH and self._gas_ok(point, me, now)

        step = size // 60  # глубина в середине каждой клетки
        bonus = DEEP_BONUS * np.minimum(depth[step // 2::step, step // 2::step], DEEP_MAX)
        cell = fix.router().nearest_of(here, fix.bushes(), allowed, bonus)
        return False, None if cell is None else fix.to_screen((cell[0] + 0.5, cell[1] + 0.5))

    @staticmethod
    def _on_screen(point):
        return SCREEN_EDGE <= point[0] <= 1280 - SCREEN_EDGE and SCREEN_EDGE <= point[1] <= 720 - SCREEN_EDGE

    def _waypoint(self, me, goal):
        """Куда идти сейчас, чтобы прийти к цели (кадр 1280x720; цель может быть и за экраном): путь считаем по всей карте,
        поэтому он может выйти за экран и вернуться, а не упирается в тупик у края. Без раскладки — сама цель."""
        if not self.fix:
            return goal
        route = self.fix.router().route(self.fix.to_cell(me), self.fix.to_cell(goal))
        step = goal
        for x, y in route[1:]:
            point = self.fix.to_screen((x + 0.5, y + 0.5))
            if not self._on_screen(point):
                return step
            step = point
        return goal if self._on_screen(goal) else step

    def _beyond(self, point, me):
        """Точка у края экрана показывает только сторону (капля союзника). По карте идём дальше в эту сторону."""
        if not self.fix:
            return point
        here, there = self.fix.to_cell(me), self.fix.to_cell(point)
        to = _unit((there[0] - here[0], there[1] - here[1]))
        return point if to is None else self.fix.to_screen((here[0] + to[0] * FAR_GOAL, here[1] + to[1] * FAR_GOAL))

    def _log_bump(self, me, now):
        """Где упёрлись: по этим строкам видно, мешает ли стена, вода или что-то, чего нет в раскладке."""
        if self.fix:
            x, y = self.fix.to_cell(me)
            dx, dy = VECTORS[tuple(self.direction)]
            ahead = KINDS.get(int(self.fix.kind_at((x + dx, y + dy))), "другое")
            self._log("bump", f"Упёрся ({self.mode}): клетка {x:.1f}, {y:.1f}, иду {'+'.join(self.direction)}, впереди {ahead}", now)

    def _stuck(self, small, now, me=None):
        """Упёрлись, если картинка почти не сдвигается дольше stuck_time, а сам боец на экране стоит.
        Камера следует за бойцом, поэтому при движении сдвигается весь фон. У края карты камера упирается,
        фон стоит, и тогда по экрану идёт сам боец."""
        if self.ref and now - self.ref[0] < MOTION_STEP:
            return self.still_since is not None and now - self.still_since > self.cfg["stuck_time"]
        h, w = small.shape[:2]
        center = small[h // 6:h * 5 // 6, w // 6:w * 5 // 6]  # без интерфейса по краям
        gray = np.float32(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY))
        if self.window is None or self.window.shape != gray.shape:
            self.window = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
        spot = self.fix.to_cell(me) if self.fix and me else None
        ref, self.ref = self.ref, (now, gray, me, spot)
        if ref is None:
            return False
        (dx, dy), _ = cv2.phaseCorrelate(ref[1], gray, self.window)
        self.speed = np.hypot(dx, dy) * SCALE / (now - ref[0])  # пикселей кадра 1280x720 в секунду
        walked = _dist(me, ref[2]) / (now - ref[0]) if me and ref[2] else 0.0
        if max(self.speed, walked) > self.cfg["stuck_speed"]:
            self.still_since = None
            return False
        if self.still_since is None:
            self.still_since, self.still_spot = now, spot
        elif spot and self.still_spot and _dist(spot, self.still_spot) >= STUCK_CELLS:
            self.still_since, self.still_spot = now, spot  # на вспышках и эффектах сдвиг фона врёт, а по карте боец ушёл
        return now - self.still_since > self.cfg["stuck_time"]
