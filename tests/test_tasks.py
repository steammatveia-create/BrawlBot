import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from bot.config import load_config
from bot.menu import Menu, Quest
from bot.roster import Roster, Stats, plan_steps, total
from bot.tasks import Tasks


def brawler(name="ЛОЛА", trophies=400, prestige=0):
    return {"name": name, "class": "damage", "trophies": trophies, "prestige": prestige}


class ProgressTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.cfg = load_config()
        self.menu = Mock()
        self.menu.locked = set()
        self.roster = Roster(root / "roster.json")
        self.tasks = Tasks(self.cfg, root, self.menu, Mock(), self.roster)
        self.tasks._bind_account = Mock()
        self.tasks._daily = Mock()
        self.enterContext(patch("bot.tasks.log"))
        self.enterContext(patch("bot.menu.log"))

    def sorted_screen(self, cards):
        """Настоящий алгоритм выбора с имитацией переходов по страницам игры."""
        self.menu.select_least_trophies.side_effect = lambda **kw: Menu.select_least_trophies(self.menu, **kw)
        self.menu.open_sorted_list.return_value = True
        self.menu.locate.side_effect = lambda key, frame: key == "sorted"
        self.menu.list_card_name.side_effect = lambda i, frame: list(cards)[i] if i < len(cards) else ""
        self.menu._inspect_card.side_effect = lambda i, name: cards[name]
        self.menu._back_to_list.return_value = True
        self.menu._confirm_card.side_effect = lambda row: row

    def test_slow_session_with_current_and_old_config(self):
        self.tasks._use(brawler())
        self.tasks.goal = 500
        self.tasks.since_select = 15
        self.menu.lobby_trophies.return_value = 420
        self.tasks._check_progress()
        self.assertIn("ЛОЛА", self.tasks.skip)
        self.assertIsNone(self.tasks.since_select)
        self.cfg["give_up_gain"] = 10
        self.assertTrue(self.tasks._slow_progress(20))  # приоритет настройки за матч
        del self.cfg["give_up_rate"]
        self.assertFalse(self.tasks._slow_progress(20))
        del self.cfg["give_up_gain"]
        self.assertTrue(self.tasks._slow_progress(20))

    def test_missing_push_trophies_are_not_zero(self):
        self.tasks.task = "push"
        self.menu.select_by_name.return_value = brawler("КОСМО", None)
        self.menu.lobby_trophies.return_value = None
        self.assertEqual(self.tasks.prepare(), "retry")
        self.assertFalse(self.roster.brawlers)
        self.menu.lobby_trophies.return_value = 0
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual(total(self.tasks.cur), 0)

    def test_empty_selection_fails_closed(self):
        self.menu.select_least_trophies.return_value = None
        self.assertEqual([self.tasks.prepare() for _ in range(3)], ["retry", "retry", "stop"])

    def test_push_respects_existing_prestige_after_failed_card_read(self):
        self.roster.update(brawler("КОСМО", 50, 1))
        self.tasks.task = "push"
        self.cfg["push"]["then"] = "stop"
        self.menu.select_by_name.return_value = brawler("КОСМО", None)
        self.menu.lobby_trophies.return_value = None
        self.assertEqual(self.tasks.prepare(), "stop")
        self.assertIsNone(self.tasks.since_select)

    def test_near_goal_recounts_after_one_match_and_handles_rollover(self):
        self.tasks._use(brawler(trophies=990))
        self.tasks.goal = 1000
        self.assertFalse(self.tasks.wants_lobby())
        self.tasks.on_match_start()
        self.assertTrue(self.tasks.wants_lobby())
        self.menu.lobby_trophies.return_value = 5
        self.tasks._check_progress()
        self.assertEqual(total(self.tasks.cur), 1005)
        self.assertEqual(self.tasks.stats.rate("ЛОЛА", 1), 15)
        self.assertIsNone(self.tasks.since_select)

    def test_recheck_failed_ocr_without_double_counting(self):
        self.tasks._use(brawler())
        self.tasks.since_select = 6
        self.menu.lobby_trophies.side_effect = [None, 42, 456]
        self.tasks._check_progress()
        self.tasks.on_match_start()
        self.assertTrue(self.tasks.wants_lobby())
        self.tasks._check_progress()
        self.assertFalse(self.tasks.stats.data)
        self.tasks.on_match_start()
        self.tasks._check_progress()
        self.assertEqual(self.tasks.stats.rate("ЛОЛА", 8), 7)
        self.assertEqual(self.tasks.misreads, 0)

    def test_old_stats_and_recent_change_in_form(self):
        stats = self.tasks.stats
        stats.path.write_text(json.dumps({"ЛОЛА": {"gain": 600, "matches": 60}}), encoding="utf-8")
        stats = Stats(stats.path)
        self.assertEqual(stats.estimate("ЛОЛА", 12, 8), 10)
        stats.add("ЛОЛА", -24, 12)
        saved = Stats(stats.path)
        self.assertLess(saved.estimate("ЛОЛА", 12, 8), saved.rate("ЛОЛА", 1))
        self.assertEqual(saved.rate("ЛОЛА", 1), 8)
        self.assertEqual(saved.estimate("БУЛЛ", 12, 8), 8)
        saved.add("БУЛЛ", 12, 1)
        self.assertAlmostEqual(saved.estimate("БУЛЛ", 12, 8), 8 + 4 / 12)

    def test_selects_faster_brawler_within_current_step(self):
        for name, trophies, gain in [("ЛОЛА", 400, 80), ("БУЛЛ", 410, 108), ("ПЭМ", 800, 140)]:
            self.roster.update(brawler(name, trophies))
            self.tasks.stats.add(name, gain, 12)
        self.sorted_screen({b["name"]: dict(b) for b in self.roster.brawlers.values()})
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual(self.tasks.cur["name"], "БУЛЛ")
        self.assertEqual(self.tasks.goal, 500)
        self.menu.select_by_name.assert_not_called()

    def test_cache_below_1000_actual_ash_above_1000(self):
        self.roster.update(brawler("ЭШ", 983))
        self.tasks.stats.add("ЭШ", 140, 12)
        self.sorted_screen({"ВИЛЛОУ": brawler("ВИЛЛОУ", 562), "ЭШ": brawler("ЭШ", 15, 1)})
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual(self.tasks.cur["name"], "ВИЛЛОУ")
        self.assertEqual(self.tasks.goal, 1000)
        self.assertEqual(total(self.roster.get("ЭШ")), 1015)
        self.menu._confirm_card.assert_called_once_with(self.tasks.cur)

    def test_verified_zero_missing_from_site_precedes_faster_brawler(self):
        other = brawler("ВИНС", 250)
        self.tasks.site_rows = self.menu.site_rows = {"ВИНС": other}
        self.menu.site_gap = (2, 600)
        self.roster.update(other)
        self.tasks.stats.add("ВИНС", 200, 12)
        zero = dict(brawler("ГРОМОЖАБЫ", 0), verified=True)
        self.sorted_screen({"ГРОМОЖАБЫ": zero, "ВИНС": other})
        self.assertEqual(self.tasks.prepare(), "play")
        self.menu._inspect_card.assert_called_once_with(0, "ГРОМОЖАБЫ")
        self.assertEqual((self.tasks.cur["name"], self.tasks.goal), ("ГРОМОЖАБЫ", 500))
        self.assertEqual(total(self.roster.get("ГРОМОЖАБЫ")), 0)
        self.assertNotIn("ГРОМОЖАБЫ", self.tasks.site_rows)
        self.assertFalse(self.tasks._read_missing(zero))
        self.assertFalse(self.tasks._read_missing(dict(zero, trophies=None), from_plan=True))
        self.assertFalse(self.tasks._read_missing(dict(zero, verified=False), from_plan=True))

    def test_unconfirmed_zero_does_not_enter_history(self):
        self.tasks.site_rows = self.menu.site_rows = {"ВИНС": brawler("ВИНС", 250)}
        self.menu.site_gap = (1, 0)
        self.sorted_screen({"РЭЙ": dict(brawler("РЭЙ", 0), verified=True)})
        self.menu._confirm_card.side_effect = lambda row: None
        self.assertEqual(self.tasks.prepare(), "retry")
        self.assertIsNone(self.roster.get("РЭЙ"))

    def test_new_unlisted_brawler_zero_sets_the_first_step(self):
        self.roster.update(brawler("ЧАРЛИ", 591))
        self.sorted_screen({"РЭЙ": brawler("РЭЙ", 0), "ЧАРЛИ": brawler("ЧАРЛИ", 652)})
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual((self.tasks.cur["name"], self.tasks.goal), ("РЭЙ", 500))

    def test_locked_brawler_before_available_is_skipped(self):
        self.sorted_screen({"БЕРРИ": None, "БУЛЛ": brawler("БУЛЛ", 161, 1)})
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertIsNone(self.roster.get("БЕРРИ"))
        self.assertEqual((self.tasks.cur["name"], self.tasks.goal), ("БУЛЛ", 1500))

    def test_slow_brawler_does_not_allow_skipping_a_step(self):
        self.tasks.skip.add("ЛОЛА")
        self.sorted_screen({"ЛОЛА": brawler("ЛОЛА", 492), "НИТА": brawler("НИТА", 520)})
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual((self.tasks.cur["name"], self.tasks.goal), ("ЛОЛА", 500))

    def test_prestige_two_stops_before_confirmation(self):
        self.sorted_screen({"ПОКО": brawler("ПОКО", 0, 2)})
        self.assertEqual(self.tasks.prepare(), "stop")
        self.menu._confirm_card.assert_not_called()
        self.assertIsNone(self.tasks.cur)

    def test_push_skips_missing_duplicate_and_wrong_search_hit(self):
        self.tasks.task = "push"
        self.cfg["push"]["brawlers"] = ["БЕРРИ", "берри", "БО", "БУЛЛ"]
        self.menu.select_by_name.side_effect = [None, brawler("БОЛТ", 460), brawler("БУЛЛ", 355)]
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual(self.menu.select_by_name.call_args_list, [call("БЕРРИ"), call("БО"), call("БУЛЛ")])
        self.assertEqual(self.tasks.cur["name"], "БУЛЛ")
        self.assertEqual(list(self.roster.brawlers), ["БУЛЛ"])
        self.assertFalse(self.tasks.push_done)

    def test_empty_push_stops_instead_of_farming_another_brawler(self):
        self.tasks.task = "push"
        self.cfg["push"].update(brawlers=["БЕРРИ"], then="trophies")
        self.menu.select_by_name.return_value = None
        self.sorted_screen({"ЧАРЛИ": brawler("ЧАРЛИ", 652)})
        self.assertEqual(self.tasks.prepare(), "stop")
        self.assertEqual(self.tasks.task, "push")
        self.assertIsNone(self.tasks.cur)
        self.menu.select_least_trophies.assert_not_called()
        self.menu.select_by_name.assert_called_once_with("БЕРРИ")
        self.assertNotIn("БЕРРИ", self.tasks.push_done)

    def test_selected_target_is_used_instead_of_plan(self):
        self.tasks.task = "push"
        self.cfg["push"].update(brawlers=["ПАЙПЕР"], target=875, then="stop")
        self.menu.select_by_name.return_value = brawler("ПАЙПЕР", 870)
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual(self.tasks.goal, 875)
        self.tasks.on_match_start()
        self.assertTrue(self.tasks.wants_lobby())
        self.menu.lobby_trophies.return_value = 876
        self.assertEqual(self.tasks.prepare(), "stop")
        self.menu.select_least_trophies.assert_not_called()
        self.assertIn("ПАЙПЕР", self.tasks.push_done)

    def test_explicit_stop_does_not_farm_an_unrequested_brawler(self):
        self.tasks.task = "push"
        self.cfg["push"].update(brawlers=["БЕРРИ"], then="stop")
        self.menu.select_by_name.return_value = None
        self.assertEqual(self.tasks.prepare(), "stop")
        self.menu.select_least_trophies.assert_not_called()

    def test_repeat_unavailable_quest_uses_next_brawler(self):
        self.tasks.task = "quests"
        self.menu.read_quests.return_value = [Quest("ВЫИГРАЙ", ["БЕРРИ"]), Quest("НАНЕСИ", ["БЕРРИ", "БРОК"])]
        self.menu.select_by_name.side_effect = [None, brawler("БРОК", 25)]
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual(self.tasks.cur["name"], "БРОК")
        self.assertEqual(self.menu.select_by_name.call_count, 2)

    def test_impossible_value_rechecks_without_another_match(self):
        self.tasks._use(brawler(trophies=492))
        self.tasks.goal = 500
        self.tasks.on_match_start()
        self.menu.lobby_trophies.side_effect = [42, 499]
        self.assertEqual(self.tasks.prepare(), "retry")
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual(self.tasks.cur["trophies"], 499)
        self.assertEqual(self.tasks.stats.rate("ЛОЛА", 1), 7)
        self.assertEqual(self.tasks.stats.data["ЛОЛА"]["matches"], 1)

    def test_custom_plan_and_ceiling_are_identical_for_console_and_selection(self):
        self.cfg["trophies"].update(plan=[1000, 500, 500, 2000], ceiling=1250)
        self.assertEqual(plan_steps(self.cfg), [500, 1000, 1250])
        self.sorted_screen({"БУЛЛ": brawler("БУЛЛ", 161, 1)})
        self.assertEqual(self.tasks.prepare(), "play")
        self.assertEqual(self.tasks.goal, 1250)

    def test_account_change_resets_disabled_search_and_selected_brawler(self):
        self.tasks.unavailable.add("БЕРРИ")
        self.tasks.push_done.add("ЛОЛА")
        self.tasks._use(brawler())
        self.menu.current = "ЛОЛА"
        self.menu.locked.add("БЕРРИ")
        self.tasks.accounts.open = Mock(return_value=self.roster.path.parent / "other")
        self.cfg["player_sync"] = False
        Tasks._bind_account(self.tasks)
        self.assertIsNone(self.tasks.cur)
        self.assertIsNone(self.menu.current)
        self.assertFalse(self.menu.locked or self.tasks.unavailable or self.tasks.push_done or self.tasks.roster.brawlers)

    def test_simulate_all_four_steps_with_stale_history(self):
        # Реальный код планировщика и счётчиков. Меню и прибавка за бой имитируются.
        points = {"РЭЙ": 0, "ЧАРЛИ": 452, "ВИЛЛОУ": 562, "ЭШ": 1015, "БУЛЛ": 1161, "ПОКО": 2000}
        self.roster.update(brawler("ЭШ", 983))
        self.roster.update(brawler("ЧАРЛИ", 852))
        self.roster.update(brawler("БЕРРИ", 0))
        self.tasks.stats.add("ЭШ", 180, 12)
        cards = {}
        self.sorted_screen(cards)
        goals = set()
        for _ in range(1000):
            cards.clear()
            for name in sorted(points, key=points.get):
                cards[name] = brawler(name, points[name] % 1000, points[name] // 1000)
            if self.tasks.cur:
                self.menu.lobby_trophies.return_value = points[self.tasks.cur["name"]] % 1000
            action = self.tasks.prepare()
            if action == "stop":
                break
            self.assertEqual(action, "play")
            current = self.tasks.cur["name"]
            minimum = min(points.values())
            goal = next(t for t in plan_steps(self.cfg) if t > minimum)
            goals.add(goal)
            self.assertEqual(self.tasks.goal, goal)
            while True:
                self.assertLess(points[current], goal)
                self.tasks.on_match_start()
                points[current] += 13
                if self.tasks.wants_lobby():
                    break
        self.assertTrue(self.tasks.stop)
        self.assertEqual(goals, {500, 1000, 1500, 2000})
        self.assertTrue(all(2000 <= value < 2013 for value in points.values()))
        self.menu.select_by_name.assert_not_called()


if __name__ == "__main__":
    unittest.main()
