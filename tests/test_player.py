import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from bot import player
from bot.account import Accounts, account_tag
from bot.config import load_config
from bot.menu import Menu
from bot.roster import Roster, total
from bot.tasks import Tasks


def sample():
    return dict(tag="#2PP", trophies=2372, count=3, brawlers=[
        dict(name="PIPER", id=16000015, display="1.3K", prestige=1, progress="656 trophies to Prestige 2"),
        dict(name="VINCE", id=16000110, display="28", prestige=0, progress=""),
        dict(name="MOE", id=16000084, display="1K", prestige=1, progress="1000 trophies to Prestige 2")])


class PlayerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.roster = Roster(self.root / "roster.json")
        self.menu = Mock()
        self.menu.locked = set()
        self.cfg = load_config()
        self.tasks = Tasks(self.cfg, self.root, self.menu, Mock(), self.roster)
        self.enterContext(patch("bot.tasks.log"))
        self.enterContext(patch("bot.player.log"))

    def test_site_totals_include_prestige_and_keep_class(self):
        rows = player.parse(sample(), "#2PP", 2372)
        self.roster.update(dict(name="ПАЙПЕР", trophies=0, prestige=0, **{"class": "marksman"}))
        self.roster.sync(rows, 3, 2372)
        saved = Roster(self.roster.path)
        self.assertEqual(saved.get("ПАЙПЕР")["class"], "marksman")
        self.assertEqual(saved.get("ПАЙПЕР")["trophies"], 344)
        self.assertEqual(saved.get("МО")["trophies"], 0)
        self.assertEqual(sum(total(b) for b in saved.recognized(self.cfg)), 2372)
        self.assertTrue((self.root / "roster.before-site.json").exists())

    def test_reject_foreign_stale_duplicate_and_bad_sum(self):
        for field, value in (("tag", "#2PG"), ("trophies", 2371), ("count", 2)):
            with self.assertRaises(ValueError):
                player.parse(dict(sample(), **{field: value}), "#2PP", 2372)
        for field, value in (("id", 16000084), ("display", "27")):
            data = sample()
            data["brawlers"][1][field] = value
            with self.assertRaises(ValueError):
                player.parse(data, "#2PP", 2372)

    def test_no_guessing_from_rounded_labels(self):
        data = sample()
        data["brawlers"][0]["progress"] = ""
        rows = player.parse(data, "#2PP", 2372)
        self.assertNotIn("ПАЙПЕР", rows)
        self.assertEqual(len(rows), 2)
        self.assertEqual(player.score(dict(prestige=0, progress="1 trophy to Prestige 1", display="999")), 999)
        with self.assertRaises(ValueError):
            player.score(dict(prestige=2, progress="656 trophies to Prestige 2", display="1.3K"))

    @patch("bot.player.load_page", return_value=sample())
    def test_stale_total_does_not_replace_verified_data(self, load):
        sync = player.Sync()
        self.assertTrue(sync.fetch("#2PP", 2372))
        self.assertFalse(sync.fetch("#2PP", 2380))
        self.assertIsNone(sync.count)
        self.assertIn("В игре 2380, на BrawlStats 2372", player.log.call_args.args[0])
        self.assertFalse(sync.fetch("#2PP", 2380))
        self.assertEqual(load.call_count, 2)

    @patch("bot.player.load_page")
    def test_only_same_tag_and_total_cached(self, load):
        sync = player.Sync()
        self.assertFalse(sync.fetch("#2PP/..", 2372))
        load.assert_not_called()
        load.return_value = sample()
        self.assertTrue(sync.fetch("#2PP", 2372))
        self.assertTrue(sync.fetch("#2PP", 2372))
        load.assert_called_once_with("#2PP")
        load.side_effect = TimeoutError()
        self.assertFalse(sync.fetch("#2PG", 2372))
        self.assertFalse(sync.fetch("#2PP", 2399))

    @patch("bot.player.identify", return_value=("#2PG", 2372))
    def test_account_changed_between_number_and_launch(self, identify):
        self.tasks.task = "push"
        self.cfg["push"]["player_tag"] = "#2PP"
        self.assertEqual(self.tasks.prepare(), "stop")
        self.menu.ensure_mode.assert_not_called()

    @patch("bot.player.ocr.read_white")
    def test_profile_total_needs_two_matching_scales(self, read):
        frame = np.zeros((720, 1280, 3), np.uint8)
        read.side_effect = [[], [Mock(text="123 456")], [Mock(text="123456")]]
        self.assertEqual(player.read_profile_total(frame), 123456)
        read.side_effect = [[Mock(text="5123456")], [Mock(text="123456")], []]
        self.assertIsNone(player.read_profile_total(frame))
        read.side_effect = [[Mock(text="0")], [Mock(text="0")]]
        self.assertEqual(player.read_profile_total(frame), 0)

    @patch("bot.tasks.time.sleep")
    @patch("bot.tasks.time.monotonic")
    @patch("bot.player.identify")
    def test_resume_after_repeated_profile_failures(self, identify, clock, sleep):
        t = self.tasks
        t.site_rows = self.menu.site_rows = {"OLD": {}}
        t.account = self.root
        t.accounts.open = Mock(return_value=self.root)
        t.sync.fetch = Mock(return_value={})
        t.since_select = 0
        t._daily = Mock()
        t._check_order = Mock()
        t.task = "trophies"
        identify.side_effect = [None] * 6 + [("#2PP", 2372)]
        clock.return_value = 10
        for i, delay in enumerate((5, 10, 20, 40, 60, 60), 1):
            self.assertEqual(t.prepare(), "retry")
            self.assertEqual(t.retry_at, clock.return_value + delay)
            self.assertEqual(t.prepare(), "retry")
            self.assertEqual(identify.call_count, i)
            clock.return_value = t.retry_at
        self.assertFalse(t.site_rows or self.menu.site_rows)
        t.accounts.open.assert_not_called()
        self.menu.ensure_mode.assert_not_called()
        self.assertEqual(t.prepare(), "play")
        self.assertEqual(t.profile_fails, 0)
        t.sync.fetch.assert_called_once_with("#2PP", 2372)

    @patch("bot.player.identify", return_value=("#2PP", 2372))
    def test_no_blind_start_while_site_is_stale(self, identify):
        self.tasks.task = "push"
        self.tasks.account = self.root
        self.tasks.accounts.open = Mock(return_value=self.root)
        self.tasks.sync.fetch = Mock(return_value={})
        for _ in range(4):
            self.tasks.retry_at = 0
            self.assertEqual(self.tasks.prepare(), "retry")
            self.assertGreater(self.tasks.retry_at, 0)
            self.assertFalse(self.tasks.stop)
        self.menu.ensure_mode.assert_not_called()
        self.menu.lobby_trophies.assert_not_called()

    @patch("bot.account.time.sleep")
    @patch("bot.account.ocr.read", return_value=[])
    def test_same_nickname_different_tags(self, read, sleep):
        accounts = Accounts(self.root)
        frame = np.zeros((720, 1280, 3), np.uint8)
        a = accounts.open(lambda: frame, "#2PP")
        b = accounts.open(lambda: frame, "#2PG")
        self.assertNotEqual(a, b)
        self.assertEqual(accounts.open(lambda: frame, "#2PP"), a)
        self.assertEqual(account_tag(b), "#2PG")

    @patch("bot.player.identify", return_value=("#2PP", 2372))
    def test_partial_profile_scope_is_reset_on_refresh(self, identify):
        t = self.tasks
        t.account = self.root
        t.accounts.open = Mock(return_value=self.root)
        self.menu.names = {}
        rows = player.parse(sample(), "#2PP", 2372)
        t.sync.fetch = Mock(return_value=rows)
        t.sync.count = len(rows) + 1
        self.assertTrue(t._bind_account())
        self.assertEqual(self.menu.site_gap, (1, 0))
        self.assertIn("ГРОМОЖАБЫ", self.menu.names.values())
        self.assertNotIn("ГРОМОЖАБЫ", self.menu.site_rows)
        t.sync.count = len(rows)
        self.assertTrue(t._bind_account())
        self.assertIsNone(self.menu.site_gap)
        t.sync.fetch.return_value = {}
        self.assertTrue(t._bind_account())
        self.assertFalse(self.menu.site_rows)
        self.assertIsNone(self.menu.site_gap)

    def test_progress_verified_by_tag_ignores_ocr(self):
        self.tasks.site_rows = player.parse(sample(), "#2PP", 2372)
        self.tasks.cur = dict(name="ПАЙПЕР", prestige=1, trophies=334)
        self.tasks.since_select = 1
        self.tasks.start_total = 1334
        self.tasks._check_progress()
        self.assertEqual(total(self.tasks.cur), 1344)
        self.menu.lobby_trophies.assert_not_called()
        self.assertIsNone(self.tasks._find_named("БРОК"))
        self.menu.select_by_name.assert_not_called()

    def test_no_news_at_launch_or_during_retry(self):
        self.cfg.update(mute_invites_every_days=0, free_rewards_every_hours=6)
        self.tasks._daily()
        self.menu.has_new_modes.assert_not_called()
        self.tasks.since_select = 0
        self.tasks.on_match_start()
        self.menu.has_new_modes.return_value = False
        self.tasks._daily()
        self.menu.collect_free.assert_not_called()
        self.tasks.on_match_start()
        self.menu.has_new_modes.return_value = True
        self.tasks._daily()
        self.tasks._daily()
        self.menu.collect_free.assert_called_once()

    @patch("bot.menu.time.sleep")
    def test_short_scroll_and_late_badge(self, sleep):
        menu = self.menu
        frames = [np.full((720, 1280, 3), n, np.uint8) for n in (0, 127, 255, 0)]
        menu._mode_frame.side_effect = [frames[0]] * 4 + [f for f in frames[1:] for _ in range(2)]
        menu.cfg = self.cfg["menu"]
        menu.locate.side_effect = [None, (333, 250)] + [None] * 8
        Menu._collect_new_modes(menu)
        menu.ctl.click.assert_called_with(333, 250)
        self.assertEqual(menu.ctl.drag.call_count, 3)
        for call in menu.ctl.drag.call_args_list:
            self.assertLessEqual(call.args[0] - call.args[2], 420)
