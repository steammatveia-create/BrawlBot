"""Локальная история боя. Не подменяем непрочитанное место нулём или поражением."""
import json
import re
from collections import Counter
from datetime import datetime

from . import ocr
from .log import log


def place_from_text(text, mode):
    line = ocr.normalize(text)
    if "КОМАНДАЛУЧШЕВСЕХ" in line:
        return 1
    match = re.fullmatch("МЕСТО([1-9З]|10)", line)
    if match:
        n = int(match[1].replace("З", "3"))
        if n <= {"solo": 10, "duo": 5, "trio": 4}.get(mode, 10):
            return n


def placement(frame, mode):
    for width, scale in ((660, 1.5), (370, 1), (385, 2)):
        lines = ocr.read(frame, (0, 0, width, 110), scale=scale)
        n = place_from_text(" ".join(l.text for l in lines), mode)
        if n:
            return n


def save(folder, event):
    try:
        with (folder / "combat_history.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError as exc:
        log(f"Не удалось сохранить разбор боя — {exc}")


def finish(combat, now):
    if combat.started is None:
        return None
    data = dict(at=datetime.now().isoformat(timespec="seconds"), name=combat.brawler or "Неизвестно",
                seconds=round(max(0, now - combat.started), 2), mode=combat.locator.mode,
                actions=dict(combat.counts), risks=dict(combat.risks),
                bumps=sum(combat.stuck_modes.values()), gas=round(combat.gas_time, 1))
    risk = ", ".join(f"{key} ×{v}" for key, v in combat.risks.items()) or "нет данных"
    counts = combat.counts
    if combat.plan_ms:
        samples = sorted(combat.plan_ms)
        avg = round(sum(samples) / len(samples), 2)
        p95 = round(samples[(95 * len(samples) - 1) // 100], 2)
        data["planning"] = dict(count=len(samples), mean_ms=avg, p95_ms=p95, urgent=combat.urgent_plans)
        log(f"Движение — {len(samples)} решений, в среднем {avg} мс, 95% до {p95} мс. "
            f"Досрочных пересчётов при угрозе — {combat.urgent_plans}.")
    log(f"Команды атаки {counts['attack']}, с упреждением {counts['lead']}, уклонения {counts['dodge']}, "
        f"супер {counts['super']}. Перед возвращением — {risk}")
    return data


def summary(folder, hero=None):
    places, last, counts, risks = [], [], Counter(), Counter()
    seconds = gain = played = verified_time = 0
    try:
        with (folder / "combat_history.jsonl").open(encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                    if hero and ocr.normalize(row["name"]) != ocr.normalize(hero):
                        continue
                    if "gain" in row:
                        if row["elapsed"] > 0:
                            gain += row["gain"]
                            verified_time += row["elapsed"]
                        continue
                    seconds += row["seconds"]
                    counts.update(row["actions"])
                    risks.update(row["risks"])
                    if row.get("place"):
                        places.append(row["place"])
                    played += 1
                    last = (last + [row])[-6:]
                except (KeyError, ValueError, TypeError):
                    continue
    except OSError:
        pass
    return dict(matches=played, places=len(places), seconds=round(seconds),
                wins=round(100 * places.count(1) / len(places), 1) if places else None,
                average=round(sum(places) / len(places), 2) if places else None,
                rate=round(3600 * gain / verified_time, 1) if verified_time else None,
                counts=dict(counts), risks=dict(risks), recent=last[::-1])
