"""Учёба по разметке. Цвета стен, препятствий, кустов, газа и кубов добавляются к своим, только если на проверочных
кадрах бот стал видеть больше и не начал ошибаться. Кнопки запоминаются, только если это не покупка и не вход
в аккаунт. Бойцов и ящики бот по цвету не выучит: их разметка показывает, насколько он точен."""
import json
import random
import shutil
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np
import yaml

from . import ocr
from .combat import CENTER, HUD_CIRCLES, SCALE
from .learned import BUTTON_MARGIN, screen_print, unsafe_text
from .vision import in_ranges, load_image, save_image

REGIONS = {"wall": "Стены", "solid": "Препятствия", "bush": "Кусты", "gas": "Газ"}
OBJECTS = {"me": "Свой боец", "mate": "Союзники", "enemy": "Враги", "crate": "Ящики", "cube": "Кубы силы"}
MIN_PIXELS = 150      # столько закрашенных пикселей уменьшенного кадра нужно, чтобы учить цвет
GOOD_RECALL = 0.9     # бот и так видит столько показанного — новый цвет не нужен
COLOR_BINS = 45 * 256  # ячейки цвета: тон по 4, насыщенность и яркость по 16
ENRICHED = 1.5        # цвет своего класса: среди показанного его во столько раз больше, чем вокруг
MIN_FRAME_RECALL = 0.35  # новый цвет должен закрывать хотя бы столько показанного на кадре, где его нашли
POOR_RECALL = 0.5     # в отчёте: кадры, где бот видит меньше этого, плохие
MAX_NEW_COLORS = 8    # столько новых цветов одного класса: у каждой карты свои, и за бой палитра меняется
MAX_SEEDS = 12        # столько неудачных попыток найти цвет на кадрах, начиная с тех, где бот видит меньше всего
MAX_BLOBS = 3         # на кадре пробовать столько самых густых цветов: первым может оказаться земля из рамки
MAX_OUTSIDE_GAIN = 0.25  # вне показанного новый цвет не должен прибавлять больше этой доли экрана: это земля из рамки
MIN_GAIN = 0.1        # новый цвет должен дать на кадре хотя бы столько: прибавка меньше — это случайный цвет из рамки
MAX_FALSE_GAIN = 0.05  # и не больше стольких новых ошибок на том, что показано как другое
MAX_OTHER_GAIN = 0.1  # на других кадрах цвет не должен прибавлять больше этой доли экрана
ERROR_WEIGHT = 3.0    # из подходящих границ цвета брать ту, где видно больше, а лишнего меньше: лишнее втрое хуже
OTHER_FRAMES = 30     # столько кадров без разметки берём для этой проверки
CUBE_FRAMES = 15      # на стольких из них считаем лишние кубы
MAX_CUBE_GAIN = 0.1   # новый цвет куба не должен прибавлять больше стольких кубов на кадр там, где их никто не отмечал
HIT_MARGIN = 30       # точка, которую нашёл бот, считается попавшей, если она в рамке с таким запасом
MIN_BUTTON_STD = 8    # однотонная «кнопка» не узнаётся
WHOLE_SCREEN = 0.25   # рамка больше этой доли экрана — это не кнопка, а весь экран
MIN_FLOOR_PIXELS = 20  # столько пикселей уменьшенного кадра закрашено «Землёй» — можно судить об ошибках на ней
MIN_FLOOR_WRONG = 0.15  # меньше этой доли — не ошибка бота, а края кисти
MAX_LOST_RECALL = 0.02  # цвет, показанный как земля, можно убрать, только если настоящего теряется не больше этого
MIN_KEPT_SHARE = 0.9   # и на других кадрах остаётся хотя бы такая часть того, что бот видел


@dataclass
class Sample:
    name: str
    frame: np.ndarray
    hsv: np.ndarray    # уменьшенный кадр
    labels: dict
    me: tuple
    masks: dict = field(default_factory=dict)
    hidden: int = 0    # сколько закрашено под кнопками игры: там бот не смотрит, это не считается


def draw_mask(items, cls):
    """Закрашенное человеком в кадре 1280x720, по порядку штрихов. Ластик стирает, что нарисовано до него, а там,
    где стёрто, — земля; что закрасили поверх стёртого — уже не земля."""
    mask = np.zeros((720, 1280), np.uint8)
    for item in items:
        if "box" in item and not item.get("area"):  # рамка вокруг объекта: ластик убирает её целиком
            if item["cls"] == cls:
                x1, y1, x2, y2 = map(int, item["box"])
                mask[y1:y2, x1:x2] = 255
            continue
        if item["cls"] == cls or (cls == "floor" and item["cls"] == "erase"):
            value = 255
        elif item["cls"] == "erase" or cls == "floor":
            value = 0
        else:
            continue
        if item.get("area"):  # закрашенный прямоугольник
            x1, y1, x2, y2 = map(int, item["box"])
            mask[y1:y2, x1:x2] = value
            continue
        if "poly" in item:  # фигура по углам
            cv2.fillPoly(mask, [np.array(item["poly"], np.int32)], value)
            continue
        points = np.array(item["pts"], np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [points], False, value, max(int(item["r"]) * 2, 1))
        for x, y in item["pts"][:1]:  # штрих из одной точки
            cv2.circle(mask, (int(x), int(y)), int(item["r"]), value, -1)
    return mask


def small_mask(items, cls):
    return cv2.resize(draw_mask(items, cls), (1280 // SCALE, 720 // SCALE), interpolation=cv2.INTER_AREA) > 127


def look(combat, frame):
    """Что видит бот на отдельном кадре: без памяти о прошлом кадре и не обучая шаблон ника."""
    sight = combat.sight
    sight.last, sight.misses, sight.learned = None, 0, {}
    return sight.look(frame)


def _make_sample(name, frame, labels, combat):
    small = cv2.resize(frame, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
    sample = Sample(name, frame, cv2.cvtColor(small, cv2.COLOR_BGR2HSV), labels, look(combat, frame).me or CENTER)
    items = labels["items"]
    for cls in (*REGIONS, "floor"):
        sample.masks[cls] = small_mask(items, cls)
    every = np.zeros(sample.hsv.shape[:2], bool)
    for cls in {item["cls"] for item in items}:
        sample.masks[cls] = sample.masks.get(cls, small_mask(items, cls))
        every |= sample.masks[cls]
    hud, text = _hud_mask(), _text_mask(frame)
    sample.masks["any"] = every & ~hud & ~text
    for cls in (*REGIONS, "floor"):
        if cls in sample.masks:
            sample.hidden += int((sample.masks[cls] & hud).sum())
            sample.masks[cls] = sample.masks[cls] & ~hud & ~text
    return sample


def _text_mask(frame):
    """Надписи поверх карты («Товарищ по команде пал!», ники, цифры): кисть задевает их, но их цвет — не цвет стены."""
    mask = np.zeros((720 // SCALE, 1280 // SCALE), bool)
    for line in ocr.read(frame):
        x1, y1, x2, y2 = line.box
        mask[max(y1 - 4, 0) // SCALE:(y2 + 4) // SCALE + 1, max(x1 - 4, 0) // SCALE:(x2 + 4) // SCALE + 1] = True
    return mask


def _hud_mask():
    """Кнопки игры поверх карты, уменьшенный кадр: цвет под ними искажён, бот там стены не ищет."""
    mask = np.zeros((720 // SCALE, 1280 // SCALE), np.uint8)
    for x, y, r in HUD_CIRCLES:
        cv2.circle(mask, (x // SCALE, y // SCALE), r // SCALE, 1, -1)
    return mask > 0


def seen(combat, cls, hsv, me):
    """Что бот считает этим классом на кадре: весь его путь обработки, а не только цвет."""
    combat._prepare_grid(hsv.shape[:2], me)
    if cls == "wall":
        return combat._wall_mask(hsv)
    if cls == "solid":
        return combat._solid_mask(hsv)
    if cls == "bush":
        return combat.bush_colour(hsv, combat.bush_hsv) > 0
    combat._gas(hsv, 0.0)
    return combat.gas_mask if combat.gas_mask is not None else np.zeros(hsv.shape[:2], bool)


def _score(combat, cls, samples, others):
    """(сколько показанного видно, сколько показанного как другое считается этим, доля экрана на чужих кадрах)."""
    hit = total = wrong = wrong_total = 0
    for s in samples:
        mask, pos = seen(combat, cls, s.hsv, s.me), s.masks[cls]
        neg = s.masks["any"] & ~pos
        hit += mask[pos].sum()
        total += pos.sum()
        wrong += mask[neg].sum()
        wrong_total += neg.sum()
    share = np.mean([seen(combat, cls, hsv, CENTER).mean() for hsv in others]) if others else 0.0
    return hit / max(total, 1), wrong / max(wrong_total, 1), float(share)


def _span(values, size, level, smooth):
    """Границы самого густого места значений: от пика в обе стороны, пока их не станет меньше этой доли пика."""
    counts = np.convolve(np.bincount(values, minlength=size).astype(float), np.ones(smooth) / smooth, "same")
    peak = int(counts.argmax())
    lo = hi = peak
    while lo > 0 and counts[lo - 1] > counts[peak] * level:
        lo -= 1
    while hi < size - 1 and counts[hi + 1] > counts[peak] * level:
        hi += 1
    return lo, hi


def _candidates(pixels):
    """Самое густое пятно цвета среди пикселей HSV: сначала тон, в нём насыщенность, в ней яркость.
    Границы от широких к узким. Края кисти задевают землю и бойцов, поэтому редкие цвета в границы не входят."""
    for level in (0.1, 0.2, 0.35, 0.5):
        part, bounds = pixels, []
        for channel, size, smooth in ((0, 180, 3), (1, 256, 15), (2, 256, 15)):
            lo, hi = _span(part[:, channel], size, level, smooth)
            part = part[(part[:, channel] >= lo) & (part[:, channel] <= hi)]
            bounds.append((lo, hi))
        (h0, h1), (s0, s1), (v0, v1) = bounds
        yield [[max(h0 - 1, 0), max(s0 - 5, 0), max(v0 - 5, 0)], [min(h1 + 1, 179), min(s1 + 5, 255), min(v1 + 5, 255)]]


def _color_bins(pixels):
    return (pixels[:, 0].astype(int) // 4) * 256 + (pixels[:, 1].astype(int) // 16) * 16 + pixels[:, 2].astype(int) // 16


def _enriched(missed, around, shown):
    """Только те незнакомые цвета, которых среди показанного заметно больше, чем вокруг него:
    рамка всегда цепляет землю, но земли вокруг рамки ещё больше."""
    bins = _color_bins(missed)
    inside = np.bincount(bins, minlength=COLOR_BINS) / max(shown, 1)
    outside = np.bincount(_color_bins(around), minlength=COLOR_BINS) / max(len(around), 1)
    return missed[inside[bins] >= ENRICHED * outside[bins]]


def _main_color(hsv):
    """Самый частый цвет: вокруг показанного это земля."""
    top = int(np.bincount(_color_bins(hsv), minlength=COLOR_BINS).argmax())
    return top // 256 * 4 + 2, top % 256 // 16 * 16 + 8, top % 16 * 16 + 8


def _is_ground(candidate, grounds):
    (h0, s0, v0), (h1, s1, v1) = candidate
    return any(h0 <= h <= h1 and s0 <= s <= s1 and v0 <= v <= v1 for h, s, v in grounds)


def _frame_stats(combat, cls, samples):
    """Для каждого кадра: сколько показанного видно, сколько показанного как другое считается этим, сколько лишнего вне показанного."""
    stats = []
    for s in samples:
        mask, pos = seen(combat, cls, s.hsv, s.me), s.masks[cls]
        neg = s.masks["any"] & ~pos
        stats.append((mask[pos].mean(), mask[neg].mean() if neg.any() else 0.0, mask[~pos].mean()))
    return np.array(stats)


def _others_share(combat, cls, others):
    """Какую долю экрана бот считает этим классом на кадрах без разметки."""
    return float(np.mean([seen(combat, cls, hsv, CENTER).mean() for hsv in others])) if others else 0.0


def _color_value(combat, cls, data, seed, base, others, share):
    """Чего стоит цвет, уже поданный бойцу. Смотрим на кадры, где он помог: цвет другой карты не должен тонуть в общем счёте.
    None — цвет не годится: не закрывает то, что показано на кадре, где его нашли, или добавляет ошибки."""
    after = _frame_stats(combat, cls, data)
    gain = after - base
    helped = gain[:, 0] >= MIN_GAIN
    if not helped[seed] or after[seed, 0] < MIN_FRAME_RECALL:
        return None
    if gain[helped, 1].mean() > MAX_FALSE_GAIN or gain[helped, 2].mean() > MAX_OUTSIDE_GAIN or gain[:, 1].max() > 2 * MAX_FALSE_GAIN:
        return None
    if _others_share(combat, cls, others) - share > MAX_OTHER_GAIN:
        return None
    return float((gain[helped, 0] - ERROR_WEIGHT * (gain[helped, 1] + gain[helped, 2])).sum())


def _best_color(combat, cls, data, seed, colors, base, others, share, grounds):
    """Лучшие границы цвета, которого бот не знает на кадре seed, или None."""
    s = data[seed]
    missed = s.hsv[s.masks[cls] & ~_covered(combat, cls, s.hsv)]
    missed = _enriched(missed, s.hsv[~s.masks[cls]], int(s.masks[cls].sum()))
    best, best_value = None, None
    for _ in range(MAX_BLOBS):
        if len(missed) < MIN_PIXELS / 2:
            break
        widest = None
        for candidate in _candidates(missed):
            widest = widest or candidate
            if _is_ground(candidate, grounds):
                continue
            combat.apply_learned({**colors, cls: colors.get(cls, []) + [candidate]})
            value = _color_value(combat, cls, data, seed, base, others, share)
            if value is not None and (best is None or value > best_value):
                best, best_value = candidate, value
        if best is not None:
            break
        missed = missed[in_ranges(missed.reshape(-1, 1, 3), [(tuple(widest[0]), tuple(widest[1]))]).ravel() == 0]
    combat.apply_learned(colors)
    return best


def _covered(combat, cls, hsv):
    """Пиксели, которые бот уже знает по цвету. Цвет стен, заливший весь экран, не считается: бот его отбрасывает."""
    if cls == "wall":
        limit = combat.cfg["walls"]["max_share"]
        return in_ranges(hsv, [r for r in combat.walls_hsv if cv2.inRange(hsv, *r).mean() / 255 <= limit]) > 0
    return in_ranges(hsv, {"solid": combat.solid_hsv, "bush": combat.bush_hsv, "gas": combat.gas_hsv}[cls]) > 0


def _learn_region(combat, cls, samples, others, colors):
    """Выучить цвет одного класса. Возвращает строку для человека."""
    name = REGIONS[cls]
    data = [s for s in samples if s.masks[cls].any()]
    if not data:
        return None
    if sum(s.masks[cls].sum() for s in data) < MIN_PIXELS:
        return False, f"{name}: показано слишком мало, закрась ещё"
    if cls == "gas":  # в рамку вокруг клубов попадает пол: выученный цвет заставлял бота бежать от пола
        combat.apply_learned(colors)
        return True, f"Газ: бот видит {_score(combat, cls, data, [])[0]:.0%} показанного. Цвет газа он знает сам и по разметке не меняет"
    combat.apply_learned(colors)
    base = _frame_stats(combat, cls, data)
    recall = before = _score(combat, cls, data, [])[0]
    poor_before = int((base[:, 0] < POOR_RECALL).sum())
    if base[:, 0].min() >= GOOD_RECALL:
        return True, f"{name}: бот и так видит {recall:.0%} показанного, новый цвет не нужен"
    grounds = [_main_color(s.hsv[~s.masks[cls]]) for s in data]
    failed, added = set(), 0
    while added < MAX_NEW_COLORS and len(failed) < MAX_SEEDS:  # на разных картах стены разного цвета: учим несколько
        seeds = [i for i in np.argsort(base[:, 0]) if base[i, 0] < GOOD_RECALL and i not in failed]
        if not seeds:
            break
        seed = int(seeds[0])
        color = _best_color(combat, cls, data, seed, colors, base, others, _others_share(combat, cls, others), grounds)
        if color is None:
            failed.add(seed)
            continue
        colors[cls] = colors.get(cls, []) + [color]
        added += 1
        combat.apply_learned(colors)
        base = _frame_stats(combat, cls, data)
    combat.apply_learned(colors)
    recall = _score(combat, cls, data, [])[0]
    poor = int((base[:, 0] < POOR_RECALL).sum())
    poor_text = f"Кадров, где бот видит меньше половины: {poor} из {len(data)}"
    if added:
        return True, f"{name}: бот видел {before:.0%} показанного, теперь {recall:.0%}, новых цветов: {added}. {poor_text}, было {poor_before}"
    return poor == 0, f"{name}: видно {recall:.0%} показанного, подходящего нового цвета нет: он совпал с тем, что показано как другое, или с землёй. {poor_text}"


def _floor_wrong(combat, cls, samples):
    """(какую долю закрашенного «Землёй» бот считает этим классом, сколько всего закрашено)."""
    hit = total = 0
    for s in samples:
        floor = s.masks.get("floor")
        if floor is not None and floor.any():
            hit += seen(combat, cls, s.hsv, s.me)[floor].sum()
            total += floor.sum()
    return hit / max(total, 1), int(total)


def _learn_exclusion(combat, cls, samples, others, colors):
    """Бот видит стену, куст или газ там, где человек закрасил «Землю»: убрать такой цвет, если настоящие не пострадают."""
    combat.apply_learned(colors)
    wrong, total = _floor_wrong(combat, cls, samples)
    if total < MIN_FLOOR_PIXELS or wrong < MIN_FLOOR_WRONG:
        return None
    name = REGIONS[cls]
    key = f"not_{cls}"
    pixels = np.concatenate([s.hsv[s.masks["floor"] & seen(combat, cls, s.hsv, s.me)] for s in samples if "floor" in s.masks])
    shown = [s for s in samples if s.masks[cls].any()]
    every = others + [s.hsv for s in samples]

    def keeps():
        recall = _score(combat, cls, shown, [])[0] if shown else 1.0
        return recall, float(np.mean([seen(combat, cls, hsv, CENTER).mean() for hsv in every]))

    recall, share = keeps()
    if len(pixels) >= MIN_FLOOR_PIXELS / 2:
        for candidate in _candidates(pixels):
            trial = {**colors, key: colors.get(key, []) + [candidate]}
            combat.apply_learned(trial)
            after = _floor_wrong(combat, cls, samples)[0]
            new_recall, new_share = keeps()
            if wrong - after >= MIN_GAIN and new_recall >= recall - MAX_LOST_RECALL and new_share >= share * MIN_KEPT_SHARE:
                colors[key] = trial[key]
                combat.apply_learned(colors)
                return True, f"{name}: на закрашенной земле бот ошибался в {wrong:.0%}, теперь в {after:.0%}"
    combat.apply_learned(colors)
    return False, f"{name}: бот ошибается на {wrong:.0%} закрашенной земли, но цвет там такой же, как у настоящих. По цвету не отделить, передай мне"


def _boxes(sample, cls):
    return [item["box"] for item in sample.labels["items"] if item["cls"] == cls and "box" in item]


def _found(view, cls):
    if cls == "me":
        return [view.me] if view.me else []
    return {"mate": view.mates, "enemy": view.enemies, "crate": view.boxes, "cube": view.cubes}[cls]


def _count_objects(combat, samples, cls):
    """(нашёл, не нашёл, лишнее). Лишнее считаем только на кадрах, которые человек отметил как готовые."""
    hits = missed = extra = 0
    for s in samples:
        found, lost, other = _compare(s.labels, look(combat, s.frame), cls)
        hits += found
        missed += lost
        extra += other
    return hits, missed, extra


def _compare(labels, view, cls):
    boxes = [i["box"] for i in labels["items"] if i["cls"] == cls and "box" in i]
    points = _found(view, cls)

    def inside(p, b):
        return b[0] - HIT_MARGIN <= p[0] <= b[2] + HIT_MARGIN and b[1] - HIT_MARGIN <= p[1] <= b[3] + HIT_MARGIN

    # Рамки с допуском перекрываются. Одну точку нельзя засчитать за два разных объекта.
    matched = {}

    def assign(box, seen):
        for i, point in enumerate(points):
            if i in seen or not inside(point, box):
                continue
            seen.add(i)
            if i not in matched or assign(matched[i], seen):
                matched[i] = box
                return True
        return False

    hits = sum(assign(box, set()) for box in boxes)
    extra = len(points) - hits if labels.get("done") else 0
    return hits, len(boxes) - hits, extra


def check_sight(root, cfg):
    """Проверить все размеченные бои за один проход без переобучения и управления игрой."""
    from .combat import Combat
    from .learned import Learned

    combat = Combat(cfg["combat"], None, root)
    combat.apply_learned(Learned(root).colors)
    totals = {cls: np.zeros(3, dtype=int) for cls in OBJECTS}
    checked = skipped = 0
    for path in sorted((root / "teach/labels").glob("combat_*.json")):
        try:
            labels = json.loads(path.read_text(encoding="utf-8"))
            if labels.get("bad") or not labels.get("items"):
                continue
            frame = load_image(root / "teach/frames" / (path.stem + ".jpg"))
            if frame.shape[:2] != (720, 1280):
                skipped += 1
                continue
            view = look(combat, frame)
            counts = {cls: _compare(labels, view, cls) for cls in OBJECTS}
        except (OSError, ValueError, KeyError, cv2.error):
            skipped += 1
            continue
        checked += 1
        for cls in OBJECTS:
            totals[cls] += counts[cls]
    print(f"Проверено кадров боя с разметкой — {checked}, пропущено из-за ошибок — {skipped}")
    if not checked:
        print("Добавь разметку боя в пункте 7 пульта.")
        return
    print(f"{'Объект':<18} {'Найдено':>12} {'Пропущено':>11} {'Без пары':>11}")
    for cls, (hits, missed, extra) in totals.items():
        print(f"{OBJECTS[cls]:<18} {hits:>5} из {hits + missed:<4} {missed:>10} {extra:>11}")
    print("Без пары — точки без соответствующей метки на готовых кадрах. Часть объектов может быть без разметки.")


def _helper_lines(combat, samples):
    """Помощников и полоски здоровья бот по разметке не учит, но видно, что он с ними делает сейчас.
    Помощники: сколько он принимает за бойцов. Полоски: сколько он находит на месте показанной (точка бота — ниже полоски)."""
    sight = combat.cfg["sight"]
    bar = sight["enemy_body_offset"]
    own_bar = sight["own_body_offset"] - 27  # полоска своего бойца — на 27 ниже центра ника
    rows = (("helper_enemy", "Помощники врага", "enemy", 0, "бот считает врагами"),
            ("helper_mate", "Помощники союзников", "mate", 0, "бот считает союзниками"),
            ("hp_me", "Своё ХП", "me", own_bar, "бот видит"),
            ("hp_mate", "ХП союзников", "mate", bar, "бот видит"),
            ("hp_enemy", "ХП врагов", "enemy", bar, "бот видит"),
            ("hp_helper_mate", "ХП помощников союзников", "mate", bar, "бот считает полоской союзника"),
            ("hp_helper_enemy", "ХП помощников врага", "enemy", bar, "бот считает полоской врага"))
    lines = []
    for cls, name, taken, up, text in rows:
        total = hits = 0
        for s in samples:
            boxes = _boxes(s, cls)
            if boxes:
                points = _found(look(combat, s.frame), taken)
                total += len(boxes)
                hits += sum(any(b[0] - HIT_MARGIN <= p[0] <= b[2] + HIT_MARGIN and b[1] - HIT_MARGIN <= p[1] - up <= b[3] + HIT_MARGIN
                                for p in points) for b in boxes)
        if total:
            lines.append((False, f"{name}: отмечено {total}, {text} {hits}. По этой разметке бот пока не учится, она копится для следующего шага"))
    arrows = sum(len(_boxes(s, "mate_arrow")) for s in samples)
    if arrows:
        found = sum(any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for p in look(combat, s.frame).markers)
                    for s in samples for b in _boxes(s, "mate_arrow"))
        lines.append((found * 2 >= arrows, f"Значки союзников за экраном: отмечено {arrows}, бот находит {found}. Они нужны ему, чтобы идти к союзникам"))
    old = sum(len(_boxes(s, "helper")) for s in samples)
    if old:
        lines.append((False, f"Помощники без стороны: {old}. Убери такие метки правой кнопкой и поставь заново: врага или союзника"))
    return lines


def _cube_rate(combat, frames):
    """Сколько кубов на кадр бот видит там, где их никто не отмечал: лишние — это кубы, за которыми он побежит зря."""
    return float(np.mean([len(look(combat, f).cubes) for f in frames])) if frames else 0.0


def _learn_cubes(combat, samples, colors, other_frames=()):
    """Цвет куба учим по серединам рамок: по краям рамки — земля."""
    data = [s for s in samples if _boxes(s, "cube")]
    if not data:
        return None
    combat.apply_learned(colors)
    hits, missed, extra = _count_objects(combat, data, "cube")
    if not missed:
        return True, f"Кубы силы: бот нашёл все {hits}, новый цвет не нужен"
    others = list(other_frames)[:CUBE_FRAMES]
    rate = _cube_rate(combat, others)
    pixels = []
    for s in data:
        hsv = cv2.cvtColor(s.frame, cv2.COLOR_BGR2HSV)
        for x1, y1, x2, y2 in _boxes(s, "cube"):
            w, h = int(x2 - x1) // 4, int(y2 - y1) // 4
            pixels.append(hsv[int(y1) + h:int(y2) - h, int(x1) + w:int(x2) - w].reshape(-1, 3))
    pixels = np.concatenate(pixels)
    pixels = pixels[in_ranges(pixels.reshape(-1, 1, 3), combat.sight.cube_hsv).ravel() == 0]
    if len(pixels) >= MIN_PIXELS:
        for candidate in _candidates(pixels):
            trial = {**colors, "cube": colors.get("cube", []) + [candidate]}
            combat.apply_learned(trial)
            new_hits, new_missed, new_extra = _count_objects(combat, data, "cube")
            if new_hits > hits and new_extra - extra <= new_hits - hits and _cube_rate(combat, others) - rate <= MAX_CUBE_GAIN:
                colors["cube"] = trial["cube"]
                return True, f"Кубы силы: бот находил {hits} из {hits + missed}, теперь {new_hits}"
    combat.apply_learned(colors)
    return False, f"Кубы силы: бот нашёл {hits} из {hits + missed}, новый цвет не помог"


def _box_share(box):
    """Какую долю экрана занимает рамка."""
    return (box[2] - box[0]) * (box[3] - box[1]) / (1280 * 720)


def _known_screen(frame, screens):
    """Обычный экран, который бот и так знает. Окно поверх него не считается: под окном экран затемнён."""
    for screen in screens:
        pos = screen.template.find(frame)
        if not pos:
            continue
        h, w = screen.template.img.shape[:2]
        found = frame[max(pos[1] - h // 2, 0):pos[1] + h // 2, max(pos[0] - w // 2, 0):pos[0] + w // 2]
        if found.mean() >= 0.75 * screen.template.img.mean():
            return screen, pos
    return None, None


def _learn_buttons(root, samples, cfg, screens):
    """Кнопки «нажимать» и «не нажимать». Возвращает (кнопки для learned.yaml, строки для человека)."""
    folder = root / "teach" / "buttons"
    shutil.rmtree(folder, ignore_errors=True)
    u = cfg["unknown_screen"]
    login = [ocr.normalize(w) for w in u["login_words"]]
    waits = []
    buttons, lines = [], []
    for s in samples:
        wide = any(i["cls"] == "never" and "box" in i and _box_share(i["box"]) >= WHOLE_SCREEN for i in s.labels["items"])
        if s.labels.get("wait") or wide:  # «не нажимать» почти на весь экран значит: на этом экране ничего не нажимать
            if _known_screen(s.frame, screens)[0]:
                lines.append((False, "Экран, где показано ждать: это обычный экран, бот и так знает, что на нём делать"))
            else:
                name = f"{s.name.rsplit('.', 1)[0]}_wait.png"
                save_image(folder / name, cv2.cvtColor(screen_print(s.frame), cv2.COLOR_GRAY2BGR))
                waits.append(f"teach/buttons/{name}")
                lines.append((True, "Экран запомнил: на нём ждать и ничего не нажимать"))
        for i, item in enumerate(s.labels["items"]):
            if item["cls"] not in ("press", "never") or "box" not in item:
                continue
            if item["cls"] == "never" and _box_share(item["box"]) >= WHOLE_SCREEN:
                continue
            press = item["cls"] == "press"
            x1, y1, x2, y2 = [int(v) for v in item["box"]]
            text_lines = ocr.read(s.frame)
            label = " ".join(l.text for l in text_lines if x1 - BUTTON_MARGIN <= l.x <= x2 + BUTTON_MARGIN
                             and y1 - BUTTON_MARGIN <= l.y <= y2 + BUTTON_MARGIN)
            shown = f"«{label}»" if label else "без текста"
            crop = s.frame[y1:y2, x1:x2]
            if crop.size == 0 or crop.std() < MIN_BUTTON_STD:
                lines.append((False, f"Кнопка {shown}: на рамке почти ничего нет, не запомнил"))
                continue
            full = ocr.normalize(" ".join(l.text for l in text_lines))
            if any(w in full for w in login):
                lines.append((False, "Окно входа в аккаунт: тут бот ничего не нажимает, не запомнил"))
                continue
            screen, pos = _known_screen(s.frame, screens)
            if press and unsafe_text(label, u["never_words"]):
                lines.append((False, f"Кнопка {shown}: похоже на покупку, такое бот не нажимает"))
                continue
            if press and screen:
                lines.append((False, f"Кнопка {shown}: это обычный экран ({screen.name}), на нём бот и так знает, что делать"))
                continue
            if screen and x1 <= (screen.click_at or pos)[0] <= x2 and y1 <= (screen.click_at or pos)[1] <= y2:
                lines.append((False, f"Кнопка {shown}: это главная кнопка экрана {screen.name}, без неё бот застрянет. Не запомнил"))
                continue
            stem = f"{s.name.rsplit('.', 1)[0]}_{i}"
            save_image(folder / f"{stem}.png", crop)
            save_image(folder / f"{stem}_screen.png", cv2.cvtColor(screen_print(s.frame), cv2.COLOR_GRAY2BGR))
            buttons.append({"press": press, "box": [x1, y1, x2, y2], "text": label,
                            "image": f"teach/buttons/{stem}.png", "screen": f"teach/buttons/{stem}_screen.png"})
            lines.append((True, f"Кнопка {shown}: {'буду нажимать на этом экране' if press else 'не буду нажимать'}"))
    return buttons, waits, lines


def _learn_aim(combat, samples, colors):
    """Медиана поправки к центру рамки. Не сдвигать прицел по единичной ошибке."""
    shifts = []
    for sample in samples:
        boxes = _boxes(sample, "enemy")
        if not boxes:
            continue
        errors = []
        for x, y, _ in look(combat, sample.frame).enemies:
            matched = [(a, b, c, d) for a, b, c, d in boxes
                       if a <= x <= c and b <= y <= d and c-a <= 135 and 30 <= d-b <= 155]
            if len(matched) == 1:
                _, b, _, d = matched[0]
                errors.append((b+d)/2-y)
        if errors:
            shifts.append(float(np.median(errors)))
    if len(shifts) >= 5:
        delta = int(round(np.median(shifts)))
        if 3 <= abs(delta) <= 16 and np.mean(np.abs(np.asarray(shifts)-delta) < 7) >= .75:
            colors["enemy_offset"] = combat.sight.enemy_offset + delta
            return True, f"Центр цели — поправка {delta:+d} пикс. по {len(shifts)} кадрам"


def _learn_projectile(samples, others, colors):
    training = []
    for sample in samples:
        crops = [sample.hsv[y//4:(b+3)//4, x//4:(a+3)//4] for x, y, a, b in _boxes(sample, "projectile")
                 if 5 <= a-x <= 64 and 5 <= b-y <= 64]
        if crops:
            pixels = np.vstack([crop.reshape(-1, 3) for crop in crops])
            bright = pixels[(pixels[:, 1] > 115) & (pixels[:, 2] > 165)]
            if len(bright) >= 3:
                training.append((bright, sample.hsv))
    if not training:
        return
    if len(training) >= 3:
        # Последний снимок не участвует в подборе. Фон проверяем по полному полю.
        for bounds in _candidates(np.vstack([p for p, _ in training[:-1]])):
            lo, hi = map(tuple, bounds)
            if any(cv2.countNonZero(cv2.inRange(p.reshape(-1, 1, 3), lo, hi)) < 3 for p, _ in training):
                continue
            controls = [h for _, h in training] + list(others[:12])
            if all(cv2.countNonZero(cv2.inRange(h, lo, hi)) < h.shape[0]*h.shape[1]*.015 for h in controls):
                colors["projectile"] = [bounds]
                return True, f"Цвет снаряда подтверждён на {len(training)} кадрах. Для уклонения нужна траектория"
    return False, "Для снаряда обведи ядро одинакового цвета хотя бы на трёх разных кадрах"


def learn(root, cfg, combat, screens, frames, other_frames):
    """frames: [(имя, кадр, разметка)]. Пишет learned.yaml и отчёт, возвращает строки [(получилось, текст)]."""
    samples = [_make_sample(name, frame, labels, combat) for name, frame, labels in frames]
    fights = [s for s in samples if s.name.startswith("combat_")]
    others = []
    for frame in other_frames:
        small = cv2.resize(frame, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
        others.append(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    colors, lines = {}, []
    for cls in REGIONS:
        for line in (_learn_region(combat, cls, samples, others, colors), _learn_exclusion(combat, cls, samples, others, colors)):
            if line:
                lines.append(line)
    if sum(s.hidden for s in samples) >= MIN_FLOOR_PIXELS:
        lines.append((False, "Часть закрашенного лежит под кнопками игры (пунктирные круги): там цвет искажён, ему не учимся. Стены и кусты под кнопками бот достраивает по соседним"))
    line = _learn_cubes(combat, samples, colors, other_frames)
    if line:
        lines.append(line)
    combat.apply_learned(colors)
    for line in (_learn_aim(combat, fights, colors), _learn_projectile(fights, others, colors)):
        if line:
            lines.append(line)
    combat.apply_learned(colors)
    for cls, name in OBJECTS.items():
        if cls == "cube":
            continue
        data = [s for s in fights if _boxes(s, cls) or s.labels.get("done")]
        hits, missed, extra = _count_objects(combat, data, cls)
        if hits + missed:
            lines.append((hits >= missed, f"{name}: бот нашёл {hits} из {hits + missed}, лишнего {extra}."))
    lines += _helper_lines(combat, samples)
    buttons, waits, button_lines = _learn_buttons(root, samples, cfg, screens)
    lines += button_lines
    if not lines:
        lines.append((False, "Пока нечему учиться: сначала покажи что-нибудь на кадрах"))
    path = root / "learned.yaml"
    if path.exists():
        shutil.copyfile(path, root / "learned.old.yaml")
    if colors or buttons or waits:
        temp = path.with_suffix(".tmp")
        temp.write_text(yaml.safe_dump({"colors": colors, "buttons": buttons, "waits": waits}, allow_unicode=True), encoding="utf-8")
        temp.replace(path)
    else:
        path.unlink(missing_ok=True)
    notes = [f"{s.name}: {s.labels['note']}" for s in samples if s.labels.get("note")]
    report = [f"{datetime.now():%d.%m.%Y %H:%M}, кадров с разметкой: {len(samples)}"]
    report += [("+ " if ok else "- ") + text for ok, text in lines] + ["", "Заметки:"] + notes
    (root / "teach" / "report.txt").write_text("\n".join(report), encoding="utf-8")
    return lines


def pick_others(files, labeled, count=OTHER_FRAMES):
    """Кадры боя без разметки: на них проверяем, что новый цвет не заливает чужие карты."""
    rest = [f for f in files if f.name.startswith("combat_") and f.name not in labeled]
    picked = random.Random(0).sample(rest, min(count, len(rest)))
    return [load_image(f) for f in picked]
