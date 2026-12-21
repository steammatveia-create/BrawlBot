"""Собрать bot/maps.json.gz — раскладки карт Столкновения из таблиц самой игры. Запускать при обновлении игры.
Нужны только текстовые таблицы (репозиторий с ассетами весит около 115 ГБ, качать его целиком незачем):
  https://raw.githubusercontent.com/tailsjs/brawl-stars-assets/master/<версия>/csv_logic/{maps,tiles,locations}.csv
  https://raw.githubusercontent.com/tailsjs/brawl-stars-assets/master/<версия>/localization/ru.csv
Запуск: python tools/make_maps.py папка_с_таблицами [версия]"""
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bot" / "maps.json.gz"
MODES = {"Showdown": "solo", "DuoShowdown": "duo", "TrioShowdown": "trio"}  # варианты Столкновения: как их зовёт config.yaml
SIZE = 60  # сетка карт Столкновения
WALL, BUSH, WATER, BOX, FREE = "#", "F", "W", "X", "."  # что остаётся от кода клетки
BOX_CODE = "4"  # ящик с кубом силы: его нет среди клеток tiles.csv, это предмет на карте


def rows(path):
    """Строки таблицы без второй строки заголовка: там типы столбцов."""
    with open(path, encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    return table[1:]


def tile_kinds(table):
    """Код клетки -> стена, куст или вода. Вода — то, что не пускает бойца, но пропускает снаряды."""
    kinds = {BOX_CODE: BOX}
    for tile in table:
        code = tile["TileCode"]
        if code in ("", ".", "-"):  # «-» — клетки, которые появляются в бою, а в раскладке их нет
            continue
        if tile["IsForest"] == "true":
            kinds[code] = BUSH
        elif tile["BlocksMovement"] == "true":
            kinds[code] = WALL if tile["BlocksProjectiles"] == "true" else WATER
    return kinds


def layouts(path):
    """Имя раскладки -> её строки. Имя стоит только в первой строке раскладки."""
    found, current = {}, None
    for row in rows(path):
        current = row["Map"] or current
        found.setdefault(current, []).append(row["Data"])
    return found


def main():
    folder = Path(sys.argv[1])
    version = sys.argv[2] if len(sys.argv) > 2 else ""
    kinds = tile_kinds(rows(folder / "tiles.csv"))
    source = layouts(folder / "maps.csv")
    with open(folder / "ru.csv", encoding="utf-8", newline="") as f:
        names = {row["TID"]: row["RU"] for row in csv.DictReader(f)}
    locations, grids, same = [], {}, {}
    for loc in rows(folder / "locations.csv"):
        mode = MODES.get(loc["GameModeVariation"])
        grid = source.get(loc["Map"], [])
        if not mode or len(grid) != SIZE or any(len(r) != SIZE for r in grid):
            continue
        cells = "".join(kinds.get(ch, FREE) for ch in "".join(grid))
        key = same.setdefault(cells, loc["Map"])  # одинаковые раскладки хранить незачем
        grids[key] = cells
        locations.append({"name": names.get(loc["TID"], ""), "map": key, "mode": mode, "on": loc["Disabled"] != "true"})
    data = {"version": version, "size": SIZE, "locations": locations, "layouts": grids}
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{OUT}: {len(locations)} вариантов, {len(grids)} раскладок, {OUT.stat().st_size / 1024:.0f} КБ")


if __name__ == "__main__":
    main()
