"""Один матч с записью кадров боя и решений. F10 останавливает тест."""
import json
import sys
import time
from datetime import datetime
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bot.bot import Bot
from bot.config import ROOT, load_config


def main():
    cfg = load_config()
    cfg.update(mute_invites_every_days=0, free_rewards_every_hours=0)
    cfg["launch"].update(auto_install=False, restart_every_hours=0)
    cfg["order"]["gain"] = 0
    out = ROOT / "recordings" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print(out, flush=True)
    bot = Bot(cfg, ROOT)
    combat = bot.combat
    step, look, tick = combat.step, combat.sight.look, bot.tick
    fps = 10
    video = cv2.VideoWriter(str(out / "match.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    if not video.isOpened():
        raise RuntimeError("Не удалось открыть запись")
    start = None
    count = 0
    actions = []
    view = None

    def observe(frame):
        nonlocal view
        view = look(frame)
        return view

    def track(method):
        def tap(action, *args, **kwargs):
            actions.append(action)
            return method(action, *args, **kwargs)
        return tap

    def record(frame):
        nonlocal count, start
        now = time.monotonic()
        start = start or now
        t = round(now - start, 3)
        actions.clear()
        step(frame)
        if not bot.win.is_foreground():
            return
        while count <= int(t * fps):
            video.write(frame)
            count += 1
        row = dict(t=t, mode=combat.mode, keys=actions, me=view.me, hp=view.hp, ammo=view.ammo,
                   enemies=view.enemies, boxes=view.boxes, lag=view.lag, direction=combat.direction,
                   ready=sorted(view.ready), mates=view.mates, mates_down=view.mates_down,
                   respawn=view.respawn, frame=count-1)
        log.write(json.dumps(row, default=lambda x: x.item()) + "\n")
        log.flush()

    def single():
        tick()
        if bot.matches and not bot.in_combat:
            bot.running = False

    bot.tick = single
    bot.tasks.wants_lobby = lambda: True
    combat.sight.look = observe
    combat.step = record
    bot.ctl.tap, bot.ctl.aim = track(bot.ctl.tap), track(bot.ctl.aim)
    try:
        with (out / "events.jsonl").open("w") as log:
            bot.run(6)
    finally:
        video.release()
        print("Кадров", count)


if __name__ == "__main__":
    main()
