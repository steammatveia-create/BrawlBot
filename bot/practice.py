"""Короткая проверка тактики в уже открытой тренировке, без подбора матча."""
import time
import threading

from . import ocr, review
from .background import BackgroundError
from .bot import Bot
from .config import ROOT, load_config
from .log import log


def training(frame):
    def text(box):
        return ocr.normalize(" ".join(line.text for line in ocr.read_white(frame, box)))
    return (text((685, 630, 805, 695)) == "ВЫЙТИ"
            and ("СМЕНАУПРАВЛЕНИЯ" in text((470, 626, 690, 696))
                 or "УРОНВСЕКУНДУ" in text((990, 24, 1280, 83))))


def practice(seconds=45):
    cfg = load_config()
    cfg["background"] = True
    bot = Bot(cfg, ROOT)
    try:
        bot.win.start(bot.launcher)
        if not training(bot.win.grab()):
            log("Открой Пайпер → Испытать → Тренировка. Бот ничего не нажал.")
            return False
        combat = bot.combat
        combat.set_brawler("ПАЙПЕР", "marksman")
        combat.locator.atlas = None  # тренировочная площадка не входит в карты Столкновения
        combat.reset()
        threading.Thread(target=bot._watch_keys, daemon=True).start()
        log(f"Тренировка Пайпер на {seconds} с. F8 — пауза, F9 или F10 — стоп")
        deadline = time.monotonic() + seconds
        check_at = time.monotonic() + .6
        while bot.running and time.monotonic() < deadline:
            if bot.paused:
                bot.ctl.release_all()
                combat.direction, combat.plan_at = None, 0.
                check_at = 0.
                time.sleep(.04)
                continue
            if time.monotonic() >= check_at:
                if not training(bot.win.grab()):
                    bot.ctl.release_all()
                    if not training(bot.win.grab()):
                        log("Тренировочная площадка больше не видна. Останавливаюсь")
                        break
                    combat.direction, combat.plan_at = None, 0.
                check_at = time.monotonic() + .6
            stamp, frame = bot.win.snapshot()
            if stamp == combat.last_frame:
                time.sleep(.003)
                continue
            combat.step(frame, stamp)
        bot.ctl.release_all()
        result = review.finish(combat, time.monotonic())
        if result:
            log(f"За {result['seconds']} с обработано кадров — {result['actions']['frames']}")
        return bool(result)
    except BackgroundError as exc:
        log(f"Ошибка тренировки — {exc}")
        return False
    finally:
        bot.running = False
        bot.ctl.release_all()
        bot.win.close()
