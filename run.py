"""Запуск бота.
    .venv\\Scripts\\python run.py         — играть
    .venv\\Scripts\\python run.py --dry   — только узнавать экраны и печатать совпадения, ничего не нажимать
    .venv\\Scripts\\python run.py --minutes 30   — поиграть 30 минут и остановиться
    .venv\\Scripts\\python run.py --task quests  — проходить квесты
    .venv\\Scripts\\python run.py --task push --brawler КОСМО --target 1000   — качать Космо до прайма
"""
import argparse
import sys

from bot.bot import Bot
from bot.config import ROOT, load_config


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Бот для Brawl Stars в BlueStacks 5")
    parser.add_argument("--dry", action="store_true", help="ничего не нажимать, только печатать, какой экран видит бот")
    parser.add_argument("--minutes", type=float, default=0, help="остановиться через N минут (0 — работать до F10)")
    parser.add_argument("--task", choices=["trophies", "quests", "push"], help="что делать (иначе task из config.yaml)")
    parser.add_argument("--brawler", help="для --task push: кого качать, через запятую: КОСМО,БОЛТ")
    parser.add_argument("--target", type=int, help="для --task push: до скольких кубков (1000 — прайм)")
    parser.add_argument("--mode", choices=["solo", "duo", "trio"], help="вариант Столкновения")
    parser.add_argument("--config", default=ROOT / "config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.task:
        cfg["task"] = args.task
    if args.brawler:
        cfg["push"]["brawlers"] = [b.strip().upper() for b in args.brawler.split(",") if b.strip()]
    if args.target:
        cfg["push"]["target"] = args.target
    if args.mode:
        cfg["game_mode"] = args.mode
    Bot(cfg, ROOT, dry=args.dry).run(args.minutes)


if __name__ == "__main__":
    main()
