"""Проверки на локальных шаблонах без окна игры, ввода и подключения к сайту."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import console
from bot import player
from bot.background import AndroidWindow
from bot.bot import Bot, Screen
from bot.config import ROOT, load_config
from bot.controls import BotStopped
from bot.panel import Panel
from bot.roster import Roster
from bot.sight import Sight
from bot.tasks import Tasks


class DetectionTests(unittest.TestCase):
    def test_screen_filter_matches_full_colour_search(self):
        rng = np.random.default_rng(118)
        frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        for cfg in load_config()["screens"]:
            with self.subTest(screen=cfg["name"]):
                t = Screen(cfg, ROOT).template
                _, _, x1, y1 = t.region
                h, w = t.img.shape[:2]
                x, y = x1 - w, y1 - h
                for opacity in (0., .52, .85, 1.):
                    noisy = frame.copy()
                    part = noisy[y:y+h, x:x+w]
                    cv2.addWeighted(t.img, opacity, part, 1 - opacity, 0, dst=part)
                    full = t.find(noisy, exact=True)
                    self.assertEqual(t.find(noisy), full)
                self.assertEqual(full, (x + w//2, y + h//2))

    def test_menu_has_priority_over_combat(self):
        bot = Bot.__new__(Bot)
        bot.screens = [Screen(s, ROOT) for s in load_config()["screens"]
                       if s["name"] in ("defeat_exit", "in_match")]
        frame = np.zeros((720, 1280, 3), np.uint8)
        for screen in bot.screens:
            t = screen.template
            x, y = t.region[:2]
            h, w = t.img.shape[:2]
            frame[y:y+h, x:x+w] = t.img
        for bot.in_combat in (False, True):
            self.assertEqual(bot._detect(frame)[0].name, "defeat_exit")

    def test_sparse_name_near_edges(self):
        sight = Sight.__new__(Sight)
        sight.cfg = {"name_threshold": .85}
        sight.name = np.zeros((11, 21), np.uint8)
        sight.name[2:8, 4:14] = 255
        sight.name[6, 9] = 0
        sight.last = None
        empty = np.zeros((360, 640), np.uint8)
        self.assertIsNone(sight._find_by_template(empty))
        for x, y in ((0, 0), (619, 349), (0, 349), (619, 0)):
            mask = empty.copy()
            mask[y:y+11, x:x+21] = sight.name
            self.assertEqual(sight._find_by_template(mask), (x+10, y+5))

    def test_wait_only_for_current_frame(self):
        win = AndroidWindow("BS", "child")
        win.latest = 20, object()
        win.ready = Mock()
        win.wait_next(19)
        win.ready.wait.assert_not_called()
        win.wait_next(20)
        win.ready.wait.assert_called_once_with(.04)
        win.error = "lost"
        win.wait_next(20)
        self.assertEqual(win.ready.wait.call_count, 1)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.menu = Mock()
        self.cfg = load_config()
        self.tasks = Tasks(self.cfg, self.root, self.menu, Mock(), Roster(self.root / "roster.json"))
        for name in ("bot.player.log", "bot.tasks.log", "bot.bot.log"):
            self.enterContext(patch(name))

    def test_duplicate_frame_cannot_confirm_profile(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.menu.win.grab.return_value = frame
        self.menu.cfg = self.cfg["menu"]
        self.enterContext(patch("bot.player.time.sleep"))
        self.enterContext(patch("bot.player.ocr.read", return_value=[Mock(text="ПУТЬ К СЛАВЕ")]))
        self.enterContext(patch("bot.player.read_tag", return_value="#2PP"))
        self.enterContext(patch("bot.player.read_profile_total", return_value=576))
        self.assertIsNone(player.identify(self.menu))
        self.menu.win.grab.side_effect = lambda: frame.copy()
        self.assertEqual(player.identify(self.menu), ("#2PP", 576))

    def test_tag_majority_is_per_pass(self):
        img = np.zeros((720, 1280, 3), np.uint8)
        candidates = [Mock(text="#2PP")]
        with patch("bot.player.ocr.read", return_value=candidates) as read:
            self.assertEqual(player.read_tag(img), "#2PP")
            self.assertEqual(read.call_count, 5)
        with patch("bot.player.ocr.read", side_effect=[candidates * 4] + [[]] * 8):
            self.assertIsNone(player.read_tag(img))

    def test_confirmed_profile_total_works_during_site_delay(self):
        t = self.tasks
        t.account = self.root
        t.accounts.open = Mock(return_value=self.root)
        t.sync.fetch = Mock(return_value={})
        t.order = t._load_order(50)
        with patch("bot.player.identify", return_value=("#2PP", 790)):
            self.assertTrue(t._bind_account())
        t._check_order()
        self.assertEqual(t.order["start"], 790)
        self.menu.account_trophies.assert_not_called()
        t.on_match_start()
        self.assertIsNone(t.profile_total)

    def test_state_keeps_other_fields_after_invalid_date(self):
        t = self.tasks
        t.state_file.write_text('{"invites_muted": 3, "free_rewards": "bad", "ok": 1}')
        self.assertEqual(t._state(), {"ok": 1})
        self.cfg.update(mute_invites_every_days=0, free_rewards_every_hours=0)
        with patch("bot.tasks._save_json") as save:
            t._daily()
            save.assert_not_called()

    def test_panel_cache_tracks_file_filter_and_account(self):
        panel = Panel()
        self.enterContext(patch("bot.panel.ROOT", self.root))
        history = self.root / "combat_history.jsonl"
        history.write_text("{}")
        with patch("bot.panel.review.summary") as summary:
            panel._history(None)
            panel._history(None)
            self.assertEqual(summary.call_count, 1)
            panel._history("БО")
            history.write_text("{}\n{}")
            panel._history("БО")
            with patch("bot.panel.current_dir", return_value=self.root / "2"):
                panel._history("БО")
            self.assertEqual(summary.call_count, 4)

    def test_pause_ends_at_deadline(self):
        b = Bot.__new__(Bot)
        b.running = b.paused = True
        b.ctl = Mock()
        b.deadline = 100
        with patch("bot.bot.time.monotonic", return_value=101), self.assertRaises(BotStopped):
            b._gate()
        b.ctl.release_all.assert_called_once()

    def test_stop_during_detection_prevents_attack(self):
        b = Bot.__new__(Bot)
        b.paused = b.running = False
        b.ctl, b.combat = Mock(), Mock()
        b._fight_frame(object(), 22, 22)
        b.ctl.release_all.assert_called_once()
        b.combat.step.assert_not_called()

    def test_expired_foreground_session_stops_keyboard_watcher(self):
        b = Bot.__new__(Bot)
        b.running = b.dry = True
        b.background = False
        b.win, b.ctl = Mock(), Mock()
        b.matches, b.pending_review = 0, None
        b.cfg = self.cfg
        with patch("bot.bot.threading.Thread"), patch("bot.bot.ctypes"), \
                patch("bot.bot.time.monotonic", side_effect=[0, 61]):
            b.run(1)
        self.assertFalse(b.running)
        b.ctl.release_all.assert_called_once()

    def test_relaunch_keeps_only_remaining_time(self):
        for name in ("ask", "clear", "time.sleep"):
            self.enterContext(patch("console." + name))
        self.enterContext(patch("console.Bot"))
        with patch("console.time.monotonic", side_effect=[0, 0, 45]), patch("console.relaunch") as relaunch:
            console.run_bot(self.cfg, {"mode": "trio", "minutes": 1}, "trophies")
        self.assertEqual(relaunch.call_args.args[-1], .25)
