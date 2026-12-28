"""Пульт бота: выбрать, что делать, посмотреть статистику бойцов. Из него собирается BrawlBot.exe."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from bot.account import Accounts, account_name, account_tag, current_dir
from bot import player
from bot.ocr import normalize
from bot.bot import Bot
from bot.config import ROOT, load_config, set_background
from bot.log import log
from bot.roster import Roster, Stats, catalog, plan_steps, total

MODES = {"solo": "Одиночное", "duo": "Парное", "trio": "Тройное"}


def clear():
    os.system("cls")


def ask(prompt, default=""):
    try:
        answer = input(prompt).strip().lstrip("﻿")  # ввод из PowerShell начинается с метки BOM
    except EOFError:
        return default
    return answer or default


def header(cfg, settings):
    print("=" * 64)
    print("  BRAWL BOT — пульт управления")
    print("=" * 64)
    limit = f"{settings['minutes']} мин" if settings["minutes"] else "без ограничения"
    print(f"  Режим: {MODES[settings['mode']]} столкновение    Время работы: {limit}")
    folder = current_dir(ROOT)
    print(f"  Последний аккаунт: {account_name(folder) if folder != ROOT else 'бот его ещё не определял'}")
    print("  Во время работы: F8 — пауза, F9, F10 или «СТОП.bat» — остановить и вернуться сюда")
    print("-" * 64)


def stats(roster, cfg, interactive=True):
    if interactive:
        clear()
    tag = account_tag(roster.path.parent)
    if player.TAG.fullmatch(tag):
        print(f"Профиль {tag}   https://brawlstats.net/player/{tag[1:]}")
    performance = Stats(roster.path.with_name("brawler_stats.json"))
    brawlers = roster.recognized(cfg)
    steps = plan_steps(cfg)
    hidden = len(roster.brawlers) + len(roster.unreadable) - len(brawlers)
    if hidden:
        print(f"Пропущено старых записей с неясным именем и дублей — {hidden}. История сохранена.")
    if roster.web_count and len(brawlers) < roster.web_count:
        print(f"На сайте точные данные для {len(brawlers)} из {roster.web_count} бойцов. Остальных не учитываю в списке.")
    if roster.web_total is not None:
        print(f"Всего на аккаунте по последней сверке BrawlStats — {roster.web_total}")
    if not brawlers:
        print("Пока пусто: бойцы попадают сюда сами, когда бот ими играет.")
        if interactive:
            ask("\nEnter — назад")
        return
    print(f"Известно бойцов — {len(brawlers)}. Последняя запись {roster.updated or '?'}\n")
    print(f"{'№':>3}  {'Боец':<16} {'Класс':<12} {'Прайм':>5} {'Кубки':>6} {'Всего':>6} {'За матч':>8}  Следующая цель")
    for i, b in enumerate(brawlers, 1):
        now = total(b)
        goal = next((t for t in steps if now < t), None)
        left = f"{goal} (ещё {goal - now})" if goal else "план выполнен"
        rate = performance.rate(b["name"], 1)
        speed = "—" if rate is None else f"{rate:+.1f}"
        print(f"{i:>3}  {b['name'][:16]:<16} {b.get('class_text', '')[:12]:<12} {b['prestige']:>5} "
              f"{b['trophies']:>6} {now:>6} {speed:>8}  {left}")
    print("\nСтупени плана по последним сохранённым данным")
    for step in steps:
        done = sum(total(b) >= step for b in brawlers)
        print(f"  {step:>5}: {done:>3} из {len(brawlers)} бойцов")
    prestiges = {}
    for b in brawlers:
        prestiges[b["prestige"]] = prestiges.get(b["prestige"], 0) + 1
    print("\nПраймы: " + ", ".join(f"прайм {p} — {n}" for p, n in sorted(prestiges.items())))
    print("Серия побед и бонус аутсайдера есть только на праймах 0 и 1 (до 2000 кубков).")
    print(f"Кубков у известных бойцов — {sum(total(b) for b in brawlers)}")
    if interactive:
        ask("\nEnter — назад")


def choose_brawlers(roster, cfg):
    """Выбрать бойцов для прокачки: номера из статистики или имена через запятую."""
    brawlers = roster.recognized(cfg)
    known = catalog(cfg)
    numbered = [b["name"] for b in brawlers]
    if brawlers:
        print("\nБойцы по возрастанию кубков, включая праймы:")
        for i, b in enumerate(brawlers, 1):
            print(f"  {i:>3}. {b['name']:<16} {total(b):>5}", end="\n" if i % 3 == 0 else "")
        print()
    else:
        print("\nИстория пуста. Показываю каталог. Доступность и кубки проверю в игре.")
        numbered = sorted(known.values())
        for i, name in enumerate(numbered, 1):
            print(f"  {i:>3}. {name:<16}", end="\n" if i % 3 == 0 else "")
        print()
    while True:
        raw = ask("Кого качать? Номера или имена через запятую (например 1,5,КОСМО). Enter — назад: ")
        names = []
        for part in raw.split(","):
            part = part.strip()
            if part.isdecimal():
                if len(part) > 6 or not 1 <= int(part) <= len(numbered):
                    print("Такого номера нет. Можно ввести имя бойца, даже если его нет в истории.")
                    break
                names.append(numbered[int(part) - 1])
            elif part:
                names.append(known.get(normalize(part), part.upper()))
        else:
            return list(dict.fromkeys(names))


def choose_target():
    while True:
        raw = ask("До скольких кубков с учётом прайма? (1000 — прайм 1, 2000 — прайм 2) [1000]: ", "1000")
        digits = "".join(raw.split())
        if digits.isdecimal() and len(digits) <= 9 and int(digits) > 0:
            return int(digits)
        print("Введи целое число больше нуля, например 850.")


def choose_gain():
    """Настройки заказа: сколько кубков поднять. Незаконченный заказ можно продолжить. Пусто — передумали.
    Какой аккаунт в игре, бот узнает в лобби: «новый» означает не продолжать прошлый заказ именно на нём."""
    try:
        order = json.loads((current_dir(ROOT) / "order.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        order = None
    if order and not order.get("finished"):
        done = order["total"] - order["start"] if order.get("start") is not None else 0
        answer = ask(f"На последнем аккаунте есть незаконченный заказ: +{done} из {order['gain']} кубков. "
                     "1 — продолжить, 2 — начать новый [1]: ", "1")
        if answer != "2":
            return {"gain": order["gain"]}
    gain = ask("Сколько кубков поднять на этом аккаунте? ", "0")
    return {"gain": int(gain), "new": True} if gain.isdigit() and int(gain) else {}


def run_bot(cfg, settings, task, **extra):
    cfg["task"] = task
    cfg["game_mode"] = settings["mode"]
    for key, value in extra.items():
        cfg[key].update(value)
    clear()
    if cfg.get("background"):
        print("Подключаюсь к игре в фоне. Оставь Brawl Stars открытой внутри BlueStacks.")
    else:
        print("Бот запускается. Кликни по окну BlueStacks, если оно не на переднем плане.")
    print("F8 — пауза, F9 или F10 — остановить, на нажатие бот отвечает сигналом. Если клавиши не помогают — запусти «СТОП.bat» в этой папке.\n")
    time.sleep(1)
    end = time.monotonic() + settings["minutes"] * 60 if settings["minutes"] else None
    for attempt in range(1, 21):
        left = (end - time.monotonic()) / 60 if end else 0
        if end and left <= 0:
            break
        try:
            bot = Bot(cfg, ROOT)
            bot.run(left)
            if not bot.restart_self:
                break
        except Exception as e:
            log(f"Ошибка запуска {attempt} из 20\n" + traceback.format_exc())
            if attempt == 20:
                break
            log("Повтор через 5 секунд")
            time.sleep(min(5, max(0, end - time.monotonic())) if end else 5)
            if (ROOT / "STOP").exists():
                break
            if not (isinstance(e, MemoryError) or "Insufficient memory" in str(e)):
                continue
        # После долгой сессии нельзя заново выдавать весь исходный лимит.
        remaining = (end - time.monotonic()) / 60 if end else 0
        if not end or remaining > 0:
            relaunch(cfg, settings, task, remaining)
        break
    ask("\nEnter — в меню")


def spawn(*args):
    """Запустить себя отдельным процессом. PYINSTALLER_RESET_ENVIRONMENT — чтобы у него была своя временная папка:
    иначе он живёт в папке этого процесса и ломается, когда этот закрывается."""
    command = [sys.executable, *args] if getattr(sys, "frozen", False) else [sys.executable, __file__, *args]
    subprocess.Popen(command, cwd=ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE,
                     env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"})


def relaunch(cfg, settings, task, minutes):
    """Запустить пульт заново с той же задачей и выйти: так освобождается вся память процесса."""
    log("Перезапускаю пульт")
    resume = {"task": task, "mode": settings["mode"], "minutes": minutes, "push": cfg["push"], "order": cfg["order"]}
    (ROOT / "resume.json").write_text(json.dumps(resume, ensure_ascii=False), encoding="utf-8")
    spawn("--resume")
    os._exit(0)


def check_computer():
    """Что нужно боту на этом компьютере. Возвращает список проблем."""
    problems = []
    try:
        from bot import ocr
        ocr._get_engine()
    except Exception:
        problems.append("Нет распознавания русского текста. Параметры Windows -> Время и язык -> Язык и регион ->"
                        " Добавить язык -> Русский (с пакетом распознавания), потом перезапусти пульт.")
    from bot.launcher import Launcher
    from bot.screen import GameWindow
    cfg = load_config()
    win = GameWindow(cfg["window"]["title"], cfg["window"]["render_child"])
    launcher = Launcher(cfg["launch"], win)
    if not launcher.available():
        problems.append("Не нашёл BlueStacks 5. Установи его или укажи папку в config.yaml -> launch -> bluestacks_path.")
    elif launcher.disk_free_gb() < 10:
        problems.append(f"На диске с BlueStacks свободно всего {launcher.disk_free_gb():.0f} ГБ, нужно хотя бы 10."
                        " При нехватке места BlueStacks и Windows могут падать: освободи диск.")
    return problems


def clean_old_temp():
    """Запуск, закрытый крестиком или снятый принудительно, оставляет на диске C временную папку на 150 МБ.
    Папку работающего бота не трогаем: её python*.dll занята и не удаляется."""
    if not getattr(sys, "frozen", False):
        return
    for folder in Path(tempfile.gettempdir()).glob("_MEI*"):
        if folder == Path(sys._MEIPASS) or not (folder / "winrt").is_dir() or time.time() - folder.stat().st_mtime < 120:
            continue  # своя, чужой программы или только что созданная (она ещё распаковывается)
        try:
            for dll in folder.glob("python3*.dll"):
                dll.unlink()
        except OSError:
            continue
        shutil.rmtree(folder, ignore_errors=True)


def sync_profile(cfg):
    """Обновить список из открытого лобби, не меняя задание и не запуская матч."""
    from bot.background import AndroidWindow
    from bot.controls import Controls
    from bot.launcher import Launcher
    from bot.menu import Menu
    from bot.screen import GameWindow
    from bot.touch import TouchControls
    background = cfg.get("background", False)
    window, inputs = (AndroidWindow, TouchControls) if background else (GameWindow, Controls)
    win = window(cfg["window"]["title"], cfg["window"]["render_child"])
    ctl = inputs(win, cfg["keys"])
    try:
        if background:
            win.start(Launcher(cfg["launch"], win))
        else:
            win.find()
            win.activate()
        menu = Menu(cfg["menu"], ROOT, win, ctl, catalog(cfg).values())
        profile = player.identify(menu)
        if not profile:
            print("Не удалось прочитать профиль. Открой лобби Brawl Stars.")
            return None
        folder = Accounts(ROOT).open(win.grab, profile[0])
        if not folder:
            return None
        roster = Roster(folder / "roster.json")
        sync = player.Sync()
        rows = sync.fetch(*profile)
        if not rows:
            return None
        roster.sync(rows, sync.count, profile[1])
        print(f"BrawlStats · {account_name(folder)} · {profile[0]} · получено {len(rows)} из {sync.count} бойцов")
        return roster
    except (RuntimeError, OSError) as exc:
        print(f"Не удалось обновить профиль: {exc}")
        return None
    finally:
        if background:
            win.close()


def main():
    if "--sync-profile" in sys.argv:
        raise SystemExit(0 if sync_profile(load_config()) else 1)
    if "--practice-piper" in sys.argv:
        from bot.practice import practice
        raise SystemExit(0 if practice() else 1)
    if "--panel" in sys.argv:
        from bot.panel import main as show_panel
        show_panel()
        return
    if "--review-video" in sys.argv:
        from bot.replay import analyze
        index = sys.argv.index("--review-video")
        if index + 1 >= len(sys.argv):
            raise SystemExit("После --review-video укажи путь к записи")
        print(analyze(sys.argv[index+1], ROOT, load_config(), limit=0 if "--no-import" in sys.argv else 90))
        return
    if "--check-background" in sys.argv:
        import win32gui
        from bot.background import AndroidWindow, BackgroundError
        from bot.launcher import Launcher
        cfg = load_config()
        win = AndroidWindow(cfg["window"]["title"], cfg["window"]["render_child"])
        try:
            win.start(Launcher(cfg["launch"], win))
            first = win.grab()
            deadline = time.monotonic() + 2
            while win.grab() is first:
                if time.monotonic() >= deadline:
                    raise BackgroundError("Нет новых кадров.")
                time.sleep(0.05)
            state = "свёрнуто" if win32gui.IsIconic(win.top) else "открыто"
            print(f"Фоновое подключение работает. Кадры обновляются. Окно BlueStacks {state}.")
        except BackgroundError as exc:
            raise SystemExit(str(exc)) from exc
        finally:
            win.close()
        return
    if "--check-plan" in sys.argv:
        from bot import arena
        print("Расчёт пути — " + ("ускоренный" if arena.available() else "обычный, Python"))
        print("Проверка сохранённой истории. Перед боем бот заново проверит карточки в игре.")
        stats(Roster(current_dir(ROOT) / "roster.json"), load_config(), interactive=False)
        return
    if "--check-sight" in sys.argv:
        from bot.teach_learn import check_sight
        check_sight(ROOT, load_config())
        return
    clean_old_temp()
    if "--teach" in sys.argv:  # BrawlBot.exe --teach — приложение обучения, отдельно от пульта
        from bot import teach
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else None  # для проверки рядом с открытым
        teach.main(window="--no-window" not in sys.argv, port=port)
        return
    problems = check_computer()
    if problems:
        print("Проверка компьютера:\n")
        for p in problems:
            print(" ! " + p)
        if "--farm" in sys.argv or "--resume" in sys.argv:  # автозапуск: некому нажать Enter
            for p in problems:
                log("Проверка компьютера: " + p)
            time.sleep(3)
        else:
            ask("\nEnter — продолжить")
    settings = None
    if "--resume" in sys.argv:  # пульт перезапустил сам себя: продолжить ту же задачу
        cfg = load_config()
        path = ROOT / "resume.json"
        resume = json.loads(path.read_text(encoding="utf-8"))
        path.unlink(missing_ok=True)
        settings = {"mode": resume["mode"], "minutes": resume["minutes"]}
        run_bot(cfg, settings, resume["task"], push=resume["push"], order=resume.get("order", {}))
    elif "--farm" in sys.argv:  # BrawlBot.exe --farm — сразу начать фарм кубков, без меню
        cfg = load_config()
        settings = {"mode": cfg["game_mode"], "minutes": 0}
        run_bot(cfg, settings, "trophies")
    elif "--gain" in sys.argv:  # BrawlBot.exe --gain 1000 — поднять столько кубков и остановиться; --new — не продолжать прошлый заказ
        cfg = load_config()
        settings = {"mode": cfg["game_mode"], "minutes": 0}
        run_bot(cfg, settings, "trophies", order={"gain": int(sys.argv[sys.argv.index("--gain") + 1]), "new": "--new" in sys.argv})
    while True:
        cfg = load_config()  # заново каждый раз: настройки могли поменять в config.yaml
        roster = Roster(current_dir(ROOT) / "roster.json")
        if settings is None:
            settings = {"mode": cfg["game_mode"], "minutes": 0}
        clear()
        header(cfg, settings)
        print("  1. Качать кубки по плану — " + " → ".join(map(str, plan_steps(cfg))))
        print("  2. Проходить квесты")
        print("  3. Качать выбранных бойцов до цели (например, до прайма)")
        print("  4. Статистика бойцов")
        print("  5. Сменить режим (одиночное / парное / тройное)")
        print("  6. Ограничить время работы")
        print("  7. Обучение: показать боту на снимках, где что")
        print("  8. Поднять заданное число кубков и остановиться")
        print("  9. Проверить зрение на размеченных кадрах без запуска игры")
        state = "включён" if cfg.get("background") else "выключен"
        print(f" 10. Фоновый режим ({state}) — переключить")
        print(" 11. Графический пульт и разбор боёв")
        print(" 12. Разобрать видеозапись и добавить кадры в обучение")
        print(" 13. Проверить Пайпер на открытой тренировочной площадке (45 с, ADB)")
        print(" 14. Сверить профиль и кубки с BrawlStats без боя")
        print("  0. Выход")
        choice = ask("\nВыбор: ", "0")  # ввод закрыт (запуск из скрипта) — выйти, а не крутить меню
        if choice == "1":
            run_bot(cfg, settings, "trophies")
        elif choice == "2":
            run_bot(cfg, settings, "quests")
        elif choice == "3":
            if cfg.get("player_sync", True):
                roster = sync_profile(cfg)
                if roster is None:
                    ask("Не удалось обновить список. Enter — назад")
                    continue
            names = choose_brawlers(roster, cfg)
            if not names:
                continue
            target = choose_target()
            then = ask("Когда все готовы: 1 — качать по плану, 2 — квесты, 3 — остановиться [3]: ", "3")
            run_bot(cfg, settings, "push", push={
                "brawlers": names, "target": target,
                "player_tag": account_tag(roster.path.parent) if cfg.get("player_sync", True) else None,
                "then": {"1": "trophies", "2": "quests"}.get(then, "stop")})
        elif choice == "4":
            stats(roster, cfg)
        elif choice == "5":
            m = ask("1 — одиночное, 2 — парное, 3 — тройное: ")
            settings["mode"] = {"1": "solo", "2": "duo", "3": "trio"}.get(m, settings["mode"])
        elif choice == "6":
            m = ask("Сколько минут работать? 0 — без ограничения: ", "0")
            settings["minutes"] = int(m) if m.isdigit() else 0
        elif choice == "7":
            spawn("--teach")
        elif choice == "8":
            order = choose_gain()
            if order:
                run_bot(cfg, settings, "trophies", order=order)
        elif choice == "9":
            from bot.teach_learn import check_sight
            check_sight(ROOT, cfg)
            ask("\nEnter — назад")
        elif choice == "10":
            enabled = not cfg.get("background", False)
            set_background(enabled)
            if enabled:
                print("В BlueStacks включи Настройки → Дополнительно → Android Debug Bridge (ADB).")
                print("Запусти Brawl Stars. Окно BlueStacks можно закрыть другими окнами.")
                ask("Enter — в меню")
        elif choice == "11":
            from bot.panel import main as show_panel
            show_panel()
        elif choice == "14":
            current = sync_profile(cfg)
            if current:
                stats(current, cfg)
            else:
                ask("Enter — в меню")
        elif choice == "13":
            from bot.practice import practice
            practice()
            ask("Enter — в меню")
        elif choice == "12":
            from bot.replay import analyze
            path = ask("Путь к записи игры (MP4, AVI или MKV), Enter — назад: ").strip('"')
            if path:
                try:
                    print(analyze(path, ROOT, cfg))
                except (ValueError, OSError, RuntimeError) as exc:
                    print(f"Не удалось прочитать запись — {exc}")
                ask("Enter — в меню")
        elif choice == "0":
            return


if __name__ == "__main__":
    os.system("chcp 65001 >nul")  # русские буквы в окне консоли
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not sys.stdin.isatty():  # команды из скрипта PowerShell приходят в UTF-8 с меткой BOM
        sys.stdin.reconfigure(encoding="utf-8-sig", errors="replace")
    os.system("title Brawl Bot")
    main()
