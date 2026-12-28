"""Что бот делает между боями, в зависимости от задачи (task в config.yaml):
  trophies — качать кубки по плану: всех бойцов до 500, потом до 1000, потом до 1500 (прайм 1 + 500)…
             Первый доступный боец в игре задаёт ступень. Среди видимых бойцов той же ступени учитываем темп набора.
             Выше потолка (trophies.ceiling) бойцов не брать.
             Если задано order.gain — то же самое, но бот останавливается, когда весь аккаунт вырос на столько кубков;
  quests   — проходить квесты «с бойцом А, Б или В»; если таких нет — качать кубки по плану;
  push     — качать выбранных бойцов (push.brawlers) до push.target кубков, потом перейти к push.then."""
import json
import time
from datetime import date, datetime

from . import ocr, player, review
from .account import Accounts, account_name
from .log import log
from .menu import doable
from .roster import Roster, Stats, plan_steps, total

MAX_PER_MATCH = 30  # больше за матч боец не набирает и не теряет: в логах самое большее 21
MAX_MISREADS = 3    # столько раз подряд числу в лобби нельзя верить — смотреть кубки на карточке бойца
STRONG_TRIES = 3    # сколько альтернатив проверить на той же ступени перед возвратом к минимуму
ORDER_PER_MATCH = 12  # заказ: столько кубков ждать за матч, чтобы вовремя выйти в лобби и не проскочить цель
ORDER_BAD_READS = 3   # столько раз подряд кубки аккаунта не прочитались — считать по кубкам бойцов
ORDER_SETTLE = 12.0   # кубки аккаунта в лобби обновляются не сразу: ждать их самое большее столько секунд
ORDER_STEP = 2.0      # и перечитывать с такой паузой


class Tasks:
    def __init__(self, cfg, root, menu, combat, roster):
        self.cfg = cfg
        self.menu = menu
        self.combat = combat
        self.roster = roster
        self.stats = Stats(root / "brawler_stats.json")
        self.state_file = root / "state.json"
        self.task = cfg["task"]
        self.since_select = None  # матчей с последнего выбора бойца; None — бойца ещё не выбирали
        self.cur = None           # выбранный боец: name, class, prestige, trophies
        self.goal = None          # до скольких кубков (с учётом прайма) качать текущего бойца
        self.start_total = None   # сколько было, когда бойца выбрали, — чтобы заметить, что он не растёт
        self.skip = set()         # медленные бойцы уступают место другим в пределах той же ступени
        self.unavailable = set()  # не повторять неудачный поиск в этом запуске на этом аккаунте
        self.push_done = set()
        self.matches_with_cur = 0
        self.unread = 0           # матчей с последнего числа кубков, которому можно верить
        self.misreads = 0         # сколько раз подряд число в лобби оказалось невозможным
        self.quest = None         # квест, ради которого выбран боец
        self.failed_quests = set()
        self.mode_fails = 0       # сколько раз подряд не удалось выбрать режим
        self.select_fails = 0
        self.stop = False
        self.reports = root / "reports"
        self.order_file = root / "order.json"
        self.order = None         # заказ: поднять столько-то кубков; у каждого аккаунта свой, читается в лобби
        self.accounts = Accounts(root)
        self.account = None       # папка аккаунта, который сейчас в игре
        self.sync = player.Sync()
        self.site_rows = {}
        self.profile_total = None
        self.profile_fails = 0
        self.retry_at = 0.0
        self.site_fails = 0
        self.rewards_pending = False
        self.batch_start = None
        self.mute_retry_at = 0.0

    # --- события из главного цикла ---

    def on_match_start(self):
        self.profile_total = None
        # После серии суммарные кубки могут остаться теми же.
        self.sync.invalidate()
        if self.since_select is not None:
            self.rewards_pending = True
            if self.batch_start is None:
                self.batch_start = time.monotonic()
            self.since_select += 1
        if self.order:
            self.order["matches"] += 1

    def wants_lobby(self):
        """На экране результатов: выйти в лобби (проверить кубки, сменить бойца) вместо «Играть снова»."""
        if self.stop or self.since_select is None:
            return True
        every = self.cfg["quests"]["recheck_every"] if self.task == "quests" else self.cfg["check_every"]
        if self.cur and self.goal and self.cur.get("trophies") is not None:
            left = self.goal - total(self.cur)
            # Выйти в лобби сразу после первого матча, в котором уже можно пересечь ступень.
            earliest = (left + MAX_PER_MATCH - 1) // MAX_PER_MATCH
            every = min(every, max(earliest - self.unread, 1))
        if self.misreads:
            every = 1
        if self.order:  # у цели проверять чаще, чтобы не проскочить её
            every = min(every, max((self.order["gain"] - self._order_done()) // ORDER_PER_MATCH, 1))
        return self.since_select >= every

    def prepare(self):
        """В лобби перед «Играть»: награды, приглашения, режим, боец.
        «play» — можно играть, «retry» — режим не выбрался, попробовать снова, «stop» — бота пора остановить.
        В другом режиме бот не играет никогда: не подтвердился нужный — «Играть» не нажимается."""
        if time.monotonic() < self.retry_at:
            time.sleep(0.25)
            return "retry"
        if self._bind_account() is False:
            self.profile_fails += 1
            delays = (5, 10, 20, 40, 60)
            delay = delays[min(self.profile_fails, len(delays)) - 1]
            self.retry_at = time.monotonic() + delay
            log(f"Профиль не подтверждён. Повтор через {delay} с. Бой не запускаю.")
            return "retry"
        if self.profile_fails and not self.stop:
            log("Профиль снова подтверждён.")
        self.profile_fails = 0
        if self.stop:
            return "stop"
        if self.retry_at > time.monotonic():
            return "retry"
        self._daily()
        variant = self.cfg["game_mode"]
        if not self.menu.ensure_mode(variant):
            self.mode_fails += 1
            if self.mode_fails >= 3:
                log(f"Не получилось выбрать режим {variant} с трёх попыток. Останавливаюсь, чтобы не играть не в том режиме")
                return "stop"
            log(f"Режим {variant} не выбрался, «Играть» не нажимаю, пробую ещё раз")
            return "retry"
        self.mode_fails = 0
        if self.since_select is not None and (self.misreads or self.wants_lobby()):
            self._check_progress()
            if self.misreads and self.since_select is not None:
                log("Не подтверждены кубки бойца, перепроверяю до следующего матча")
                return "retry"
        self._check_order()
        if self.stop:
            return "stop"
        if self.since_select is None:
            self._select_brawler()
        if self.stop:
            return "stop"
        if self.since_select is None:
            self.select_fails += 1
            if self.select_fails >= MAX_MISREADS:
                log("Не удалось подтвердить бойца за три попытки. Останавливаюсь в лобби")
                return "stop"
            log("Боец не подтверждён, повторяю выбор")
            return "retry"
        self.select_fails = 0
        return "play"

    def _bind_account(self):
        """В лобби: чей это аккаунт. Другой аккаунт — другие бойцы, статистика, заказ, отметки и ник над бойцом."""
        self.site_rows = self.menu.site_rows = {}
        self.menu.site_gap = None
        self.profile_total = None
        profile = None
        if self.cfg.get("player_sync", True):
            profile = player.identify(self.menu)
            if not profile:
                return False
            expected = self.cfg.get("push", {}).get("player_tag") if self.task == "push" else None
            if expected and profile[0] != expected:
                log("Аккаунт сменился после выбора бойцов. Выбери цель заново.")
                self.stop = True
                return True
        folder = self.accounts.open(self.menu.win.grab, profile[0] if profile else None)
        if folder is None:
            return False
        if folder != self.account:
            self._switch_account(folder)
        if profile:
            self.profile_total = profile[1]
            rows = self.sync.fetch(*profile)
            if rows:
                self.roster.sync(rows, self.sync.count, profile[1])
                self.site_rows = self.menu.site_rows = rows
                if len(rows) < self.sync.count:
                    self.menu.site_gap = (self.sync.count - len(rows), profile[1] - sum(map(total, rows.values())))
                    # Каталог помогает прочитать имена новых бойцов. Наличие проверяем на экране.
                    self.menu.names.update({ocr.normalize(n): n for n in player.NAMES.values()})
                self.menu.names.update({k: r["name"] for k, r in rows.items()})
            if self.task == "push" and (not rows or (self.cur and ocr.normalize(self.cur["name"]) not in rows)):
                self.site_fails += 1
                delay = 35 if self.site_fails < 3 else 120
                self.retry_at = time.monotonic() + delay
                log(f"Нет свежих кубков BrawlStats. Повтор через {delay} с. Бой не запускаю.")
            else:
                self.retry_at = self.site_fails = 0
        return True

    def _switch_account(self, folder):
        if folder == self.account:
            return
        self.rewards_pending = False
        self.account = folder
        self.profile_total = None
        self.site_fails = self.mode_fails = 0
        self.mute_retry_at = 0.0
        self.roster = Roster(folder / "roster.json")
        self.stats = Stats(folder / "brawler_stats.json")
        self.batch_start = None
        self.state_file = folder / "state.json"
        self.order_file = folder / "order.json"
        self.combat.sight.use_name(folder / "own_name.png")
        self.cur, self.goal, self.quest, self.since_select = None, None, None, None
        self.skip, self.failed_quests = set(), set()
        self.push_done, self.unavailable = set(), set()
        self.menu.current = None
        self.menu.locked.clear()
        self.task = self.cfg["task"]
        self.matches_with_cur = self.unread = self.misreads = self.select_fails = 0
        order = self.cfg.setdefault("order", {"gain": 0})
        if order.pop("new", False):  # просили новый заказ: прошлый на этом аккаунте не продолжать
            self.order_file.unlink(missing_ok=True)
        self.order = self._load_order(order.get("gain", 0))
        log(f"Аккаунт: {account_name(folder)}, распознано бойцов в истории: {len(self.roster.recognized(self.cfg))}")

    # --- прогресс текущего бойца ---

    def _check_progress(self):
        """Прочитать кубки текущего бойца в лобби; если он дошёл до цели или не растёт — выбрать другого."""
        self.unread += self.since_select
        self.since_select = 0  # следующая проверка через check_every матчей
        if not self.cur:  # бойца выбрать не вышло (например, пропала связь) — попробовать снова
            self.since_select = None
            return
        row = self.site_rows.get(ocr.normalize(self.cur["name"]))
        shown = row["trophies"] if row else self.menu.lobby_trophies()
        if shown is None:
            self.misreads += 1
            if self.misreads >= MAX_MISREADS:
                self.since_select = None
            return
        if row:
            plausible = self.cur["trophies"] is None or abs(total(row) - total(self.cur)) <= MAX_PER_MATCH * self.unread
            prestige = row["prestige"] if plausible else None
        else:
            prestige = self._prestige_at(shown)
        if prestige is None:
            self.misreads += 1
            log(f"{self.cur['name']}: в лобби прочиталось {shown}, но было {total(self.cur)}, "
                f"за {self.unread} матчей так не выйти — не верю")
            if self.misreads >= MAX_MISREADS:
                self.since_select = None  # при выборе бойца кубки читаются с его карточки
            return
        before = None if self.cur["trophies"] is None else total(self.cur)
        played, self.unread, self.misreads = self.unread, 0, 0
        self.cur.update(prestige=prestige, trophies=shown)
        now = total(self.cur)
        self.roster.update(dict(self.cur))
        log(f"{self.cur['name']}: {now} кубков, цель {self.goal}")
        self.matches_with_cur += played
        if before is not None and played:
            self.stats.add(self.cur["name"], now - before, played)
            if self.batch_start is not None and self.account:
                review.save(self.account, dict(name=self.cur["name"], gain=now - before,
                                               elapsed=round(time.monotonic() - self.batch_start, 2)))
            self.batch_start = None
            if self.order:
                self.order["brawlers"][self.cur["name"]] = self.order["brawlers"].get(self.cur["name"], 0) + now - before
        if self.goal and now >= self.goal:
            log(f"{self.cur['name']} дошёл до {self.goal}!")
            if self.task == "push":
                self._next_push()
            else:
                self.since_select = None
        elif self.task != "push" and self._slow_progress(now - self.start_total):
            log(f"{self.cur['name']}: за {self.matches_with_cur} матчей {now - self.start_total:+d} кубков, это мало — беру другого бойца")
            self.skip.add(self.cur["name"])
            self.since_select = None
        elif self.task == "quests":
            self.since_select = None  # перечитать задания после серии, даже если боец набирает кубки

    def _slow_progress(self, gain):
        if self.matches_with_cur < self.cfg.get("give_up_after", 15):
            return False
        if "give_up_rate" not in self.cfg and "give_up_gain" in self.cfg:
            return gain < self.cfg["give_up_gain"]  # старый конфиг задавал прирост за всю серию
        return gain < self.cfg.get("give_up_rate", 5) * self.matches_with_cur

    def _prestige_at(self, shown):
        """Прайм бойца, у которого в лобби столько кубков; None, если за сыгранные матчи так не выйти: OCR ошибся.
        В новом прайме счёт начинается заново: с 990 на 5 — это 15 кубков, а с 531 на 58 — потерянная цифра."""
        prestige, was = self.cur["prestige"], self.cur["trophies"]
        if not 0 <= shown <= 1000:
            return None
        if was is None:
            return prestige
        reach = MAX_PER_MATCH * self.unread
        if abs(shown - was) <= reach:
            return prestige
        if shown < was and 1000 - was + shown <= reach:
            return prestige + 1
        return None

    def _next_push(self):
        if self.cur:
            self.push_done.add(ocr.normalize(self.cur["name"]))
        self.since_select = None

    # --- заказ: поднять столько-то кубков ---

    def _load_order(self, gain):
        """Незаконченный заказ на столько же кубков продолжить: бот мог перезапуститься. Иначе начать новый."""
        if not gain:
            return None
        try:
            order = json.loads(self.order_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            order = None
        if order and order.get("gain") == gain and not order.get("finished"):
            log(f"Продолжаю заказ: уже +{order['total'] - order['start'] if order['start'] is not None else 0} из {gain} кубков")
            return order
        return {"gain": gain, "start": None, "total": None, "matches": 0, "read_at": 0, "bad_reads": 0, "brawlers": {},
                "started": datetime.now().isoformat(timespec="seconds"), "finished": None}

    def _order_done(self):
        """Сколько кубков заказа уже набрано. Кубки бойцов — запасной счёт, если кубки аккаунта долго не читаются."""
        o = self.order
        done = o["total"] - o["start"] if o["start"] is not None else 0
        return max(done, sum(o["brawlers"].values())) if o["bad_reads"] >= ORDER_BAD_READS or o["start"] is None else done

    def _save_order(self):
        _save_json(self.order_file, self.order)

    def _check_order(self):
        """В лобби: прочитать кубки аккаунта и остановиться, если цель взята. Это единственное, что нажимать не требуется:
        бот просто больше не жмёт «Играть»."""
        o = self.order
        if not o or o["finished"]:
            return
        shown = self._read_account()
        if shown is None:
            o["bad_reads"] += 1
        elif o["start"] is None:
            o["start"] = o["total"] = shown
            o["read_at"], o["bad_reads"] = o["matches"], 0
            log(f"Заказ: поднять {o['gain']} кубков. Сейчас на аккаунте {shown}, цель {shown + o['gain']}")
        else:
            if abs(shown - o["total"]) <= MAX_PER_MATCH * (o["matches"] - o["read_at"]):
                o["total"], o["read_at"], o["bad_reads"] = shown, o["matches"], 0
            else:
                o["bad_reads"] += 1
                log(f"Заказ: кубки аккаунта прочитались как {shown}, было {o['total']} — не верю")
        done = self._order_done()
        self._save_order()
        log(f"Заказ: +{done} из {o['gain']} кубков, сыграно матчей: {o['matches']}")
        if done >= o["gain"]:
            self._end_order(f"Заказ выполнен: +{done} кубков")

    def _fit_total(self, shown):
        """OCR потерял первые цифры: у прошлого числа они те же."""
        digits = str(self.order["total"])
        if shown is None or self.order["total"] is None or len(str(shown)) >= len(digits):
            return shown
        return int(digits[:len(digits) - len(str(shown))] + str(shown))

    def _read_account(self):
        """Кубки аккаунта. В лобби они обновляются не сразу: сразу после боя там ещё прошлое число. Поэтому первое число берём
        с паузой, а дальше ждём, пока рост аккаунта догонит рост бойцов: кубки бойца на экране уже свежие."""
        o = self.order
        if self.profile_total is not None:
            return self.profile_total
        if o["start"] is None:
            time.sleep(ORDER_SETTLE)
            return self.menu.account_trophies()
        end = time.monotonic() + ORDER_SETTLE
        shown = self._fit_total(self.menu.account_trophies())
        while (shown is None or shown - o["start"] < sum(o["brawlers"].values())) and time.monotonic() < end:
            time.sleep(ORDER_STEP)
            shown = self._fit_total(self.menu.account_trophies())
        return shown

    def _end_order(self, result):
        """Закончить заказ, записать отчёт и остановить бота в лобби."""
        o = self.order
        o["finished"] = datetime.now().isoformat(timespec="seconds")
        self._save_order()
        hours = (datetime.fromisoformat(o["finished"]) - datetime.fromisoformat(o["started"])).total_seconds() / 3600
        done = self._order_done()
        name = account_name(self.account) if self.account else "?"
        lines = [result, f"Аккаунт: {name}", f"Заказано: {o['gain']} кубков", f"Было на аккаунте: {o['start']}", f"Стало: {o['total']}",
                 f"Матчей: {o['matches']}", f"Времени: {hours:.1f} ч", f"Кубков в час: {done / max(hours, 0.01):.0f}",
                 f"Начало: {o['started']}", f"Конец: {o['finished']}", "По бойцам:"]
        lines += [f"  {name}: {gain:+d}" for name, gain in sorted(o["brawlers"].items(), key=lambda kv: -kv[1])]
        self.reports.mkdir(exist_ok=True)
        path = self.reports / f"order_{datetime.now():%Y%m%d_%H%M%S}.txt"
        path.write_text("\n".join(lines), encoding="utf-8")
        log(f"{result}, {o['matches']} матчей, {hours:.1f} ч. Отчёт: {path}")
        self.stop = True

    # --- выбор бойца ---

    def _select_brawler(self):
        if self.task == "push" and self._select_push():
            return
        if self.task == "quests" and self._select_for_quest():
            return
        self._select_plan()

    def _select_plan(self):
        """Ступень задаёт минимум в игре. Вчерашние кубки в файле могут быть устаревшими."""
        ceiling = self.cfg["trophies"]["ceiling"]
        info = self.menu.select_least_trophies(skip=self.unavailable, choose=self._plan_order,
                                               observe=self._observe_plan_card)
        if not self._read_missing(info, from_plan=True):
            return
        if total(info) >= ceiling:
            log(f"Минимум в списке {total(info)}, достигнут потолок {ceiling}. Останавливаюсь")
            self.stop = True
            if self.order and not self.order["finished"]:
                self._end_order(f"Заказ не закончен: +{self._order_done()} из {self.order['gain']}, бойцов ниже потолка не осталось")
            return
        if self._use(info):
            self.goal = self._next_step(info, ceiling)
            log(f"План: {info['name']} {total(info)} -> {self.goal}")

    def _observe_plan_card(self, info):
        # Для пропущенного сайтом бойца запись делает _use после повторной проверки и выхода в лобби.
        if not self.site_rows or ocr.normalize(info["name"]) in self.site_rows:
            self.roster.update(info)

    def _plan_order(self, first, visible):
        """Предложить более быстрых бойцов с экрана. Menu ещё раз сверит их фактические кубки."""
        ceiling = self.cfg["trophies"]["ceiling"]
        step = self._next_step(first, ceiling)
        if total(first) >= ceiling:
            return ceiling, []
        log(f"Минимум на экране: {first['name']} {total(first)}, ближайшая цель {step}")
        slow = {ocr.normalize(n) for n in self.skip}
        rotate = ocr.normalize(first["name"]) in slow
        if total(first) == 0 and not rotate:
            return step, []
        alternatives = []
        for name in visible:
            if ocr.normalize(name) in slow:
                continue
            known = self.roster.get(name)
            if not known:
                if rotate:
                    alternatives.append((0, name))
                continue
            if total(first) <= total(known) < step and (rotate or self._speed(known) > self._speed(first)):
                alternatives.append((self._speed(known), name))
        alternatives.sort(key=lambda pair: pair[0], reverse=True)
        return step, [name for _, name in alternatives[:STRONG_TRIES]]

    def _read_missing(self, info, *, from_plan=False):
        """Нечитаемая карточка не означает ноль кубков. Сначала проверяем лобби и список аккаунта."""
        if not info or not info.get("name"):
            return False
        if self.site_rows:
            row = self.site_rows.get(ocr.normalize(info["name"]))
            if row:
                info.update(prestige=row["prestige"], trophies=row["trophies"])
            elif not (from_plan and self.menu.site_gap is not None and info.get("verified")
                      and info.get("trophies") is not None):
                return False
        if info.get("trophies") is None:
            known = self.roster.get(info["name"])
            shown = self.menu.lobby_trophies()
            if known:
                info["prestige"] = known["prestige"]
                if shown is None and self.task == "push" and total(known) >= self.cfg["push"]["target"]:
                    # По старой записи допустимо пропустить уже достигнутую цель, но не начинать матч.
                    shown = known["trophies"]
            if shown is None:
                log(f"Не вижу кубки бойца «{info['name']}»")
                return False
            info["trophies"] = shown
        return (isinstance(info.get("prestige"), int) and info["prestige"] >= 0
                and isinstance(info["trophies"], int) and 0 <= info["trophies"] <= 1000)

    def _next_step(self, brawler, ceiling):
        return min(next((t for t in plan_steps(self.cfg) if total(brawler) < t), ceiling), ceiling)

    def _speed(self, brawler):
        """Сколько кубков за матч ждать от бойца: что вышло на деле, а если матчей ещё мало — среднее по его классу."""
        t = self.cfg["trophies"]
        prior = t["class_rate"].get(brawler.get("class"), t["class_rate"]["unknown"])
        return self.stats.estimate(brawler["name"], t["known_after"], prior)

    def _find_named(self, name):
        """Не зачислять соседнего бойца из поиска и не повторять тот же запрос для каждого квеста."""
        key = ocr.normalize(name)
        if not key or key in self.unavailable:
            return None
        if self.site_rows and key not in self.site_rows:
            log(f"«{name}» нет в списке BrawlStats. Точные кубки неизвестны, пропускаю.")
            return None
        info = self.menu.select_by_name(name)
        if not info or ocr.normalize(info.get("name", "")) != key:
            log(f"Выбор «{name}» не подтверждён, пропускаю этот запрос до конца запуска")
            self.unavailable.add(key)
            return None
        return info

    def _select_push(self):
        push = self.cfg["push"]
        log(f"Выбранные бойцы — {', '.join(push['brawlers'])}. Цель каждого — {push['target']} кубков с учётом прайма")
        unreadable = False
        for name in push["brawlers"]:
            key = ocr.normalize(name)
            if key in self.push_done or key in self.unavailable:
                continue
            if key in self.site_rows and total(self.site_rows[key]) >= push["target"]:
                log(f"{name}: цель уже достигнута по данным BrawlStats")
                self.push_done.add(key)
                continue
            info = self._find_named(name)
            if not info:
                continue
            if not self._read_missing(info):
                unreadable = True
                continue
            if total(info) >= push["target"]:
                self.roster.update(dict(info))
                log(f"{info['name']} уже на {total(info)} — цель {push['target']} взята")
                self.push_done.add(key)
                continue
            self._use(info)
            self.goal = push["target"]
            log(f"Качаю {info['name']}: {total(info)} -> {self.goal}")
            return True
        if unreadable:
            return True  # вернуться в лобби и повторить чтение, не играть вслепую
        if not self.push_done:
            log("Ни один выбранный боец не подтверждён. Останавливаюсь без запуска общего плана")
            self.stop = True
            return True
        log(f"Список исчерпан. Достигли цели {len(self.push_done)}, недоступны {len(self.unavailable)}. Дальше {push['then']}")
        if push["then"] == "stop":
            self.stop = True
            return True
        self.task = push["then"]
        return False

    def _select_for_quest(self):
        quests = [q for q in self.menu.read_quests() if doable(q) and q.key not in self.failed_quests]
        if self.quest and not any(q.key == self.quest.key for q in quests):
            log(f"Квест выполнен: {self.quest.text}")
        self.quest = None
        # сначала те, где сделано больше всего
        for quest in sorted(quests, key=lambda q: -(q.progress or 0)):
            log(f"Квест: {quest.text}")
            for name in quest.brawlers:
                info = self._find_named(name)
                if self._read_missing(info) and self._use(info):
                    self.quest = quest
                    self.goal = None
                    return True
            self.failed_quests.add(quest.key)
        log("Нет квестов с бойцами, которых можно взять, — качаю кубки по плану")
        return False

    def _use(self, info):
        """Боец выбран: запомнить его и подобрать тактику под класс и особенности."""
        self.batch_start = None
        if not info:
            return False
        self.cur = dict(info)
        self.start_total = total(info) if info.get("trophies") is not None else 0
        self.matches_with_cur = self.unread = self.misreads = 0
        if info.get("trophies") is not None:
            self.roster.update(dict(info))
        self.combat.set_brawler(info["name"], info.get("class", "unknown"))
        self.since_select = 0
        return True

    # --- раз в день ---

    def _daily(self):
        state = self._state()
        days = self.cfg["mute_invites_every_days"]
        last = state.get("invites_muted")
        if days and time.monotonic() >= self.mute_retry_at and (not last or (date.today() - date.fromisoformat(last)).days >= days):
            self.mute_retry_at = time.monotonic() + 3600
            if self.menu.mute_invites():
                state["invites_muted"] = date.today().isoformat()
                _save_json(self.state_file, state)
        hours = self.cfg["free_rewards_every_hours"]
        last = state.get("free_rewards")
        pending, self.rewards_pending = self.rewards_pending, False
        if pending and hours and (not last or (datetime.now() - datetime.fromisoformat(last)).total_seconds() >= hours * 3600):
            if self.menu.has_new_modes():
                self.menu.collect_free()
                state["free_rewards"] = datetime.now().isoformat(timespec="minutes")
                _save_json(self.state_file, state)

    def _state(self):
        try:
            state = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(state, dict):
            return {}
        for key, parse in (("invites_muted", date.fromisoformat), ("free_rewards", datetime.fromisoformat)):
            if key in state:
                try:
                    parsed = parse(state[key])
                    if getattr(parsed, "tzinfo", None):
                        state.pop(key)
                except (TypeError, ValueError):
                    state.pop(key)
        return state


def _save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)
