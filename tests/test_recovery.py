import unittest
from unittest.mock import Mock, patch

from bot.background import BackgroundError, LinkLost, StaleFrame
from bot.bot import Bot, LowMemory


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        b = self.bot = Bot.__new__(Bot)
        b.running = b.background = b.paused = True
        b.in_combat = b.waiting_login = False
        b.win, b.menu, b.ctl, b.launcher = Mock(), Mock(), Mock(), Mock()
        b.cfg = dict(window=dict(title="BS", render_child="child"),
                     launch=dict(restart_every_hours=0),
                     memory=dict(min_free_gb=6, critical_free_gb=3,
                                 max_bot_gb=2, log_every_minutes=10))
        b.mem_checked = b.mem_logged = 0
        self.now = 100
        self.enter_patch("bot.bot.log")
        self.enter_patch("bot.bot.time.monotonic", side_effect=lambda: self.now)
        self.enter_patch("bot.bot.time.sleep", side_effect=self.advance)

    def enter_patch(self, name, **kwargs):
        p = patch(name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def advance(self, seconds):
        self.now += seconds

    def test_memory_waits_for_both_limits_and_preserves_manual_pause(self):
        b = self.bot
        self.enter_patch("bot.bot.process_gb", return_value=0.4)
        self.enter_patch("bot.bot.system_free", side_effect=[(5, 2.9), (0.3, 7), (4, 2), (4, 3.1)])
        with self.assertRaises(LowMemory) as caught:
            b._check_memory(self.now)
        self.assertTrue(b._recover(caught.exception, 130))
        self.assertEqual(self.now, 115)
        self.assertTrue(b.paused)
        b.ctl.release_all.assert_called_once()
        b.win.snapshot.assert_called_once()
        b.launcher.restart.assert_not_called()

    def test_background_runs_below_soft_limit(self):
        self.enter_patch("bot.bot.process_gb", return_value=0.3)
        self.enter_patch("bot.bot.system_free", return_value=(4.8, 5.6))
        self.bot._check_memory(self.now)
        self.assertTrue(self.bot.running)
        self.bot.launcher.restart.assert_not_called()

    def test_short_stall_keeps_stream(self):
        b = self.bot
        b.win.latest = (97, object())
        b.win.snapshot.side_effect = [StaleFrame(), (100, object())]
        self.assertTrue(b._recover(StaleFrame(), 120))
        b.win.close.assert_not_called()

    def test_long_stall_failed_retry_then_new_stream(self):
        b = self.bot
        old = b.win
        old.latest = (97, object())
        old.snapshot.side_effect = StaleFrame()
        failed, good = Mock(), Mock()
        failed.start.side_effect = LinkLost()
        self.enter_patch("bot.bot.AndroidWindow", side_effect=[failed, good])
        self.assertTrue(b._recover(StaleFrame(), 120))
        self.assertGreaterEqual(self.now, 107)
        old.close.assert_called_once()
        failed.close.assert_called_once()
        for owner in (b, b.menu, b.launcher, b.ctl):
            self.assertIs(owner.win, good)
        good.snapshot.assert_called_once()

    def test_stop_and_deadline(self):
        b = self.bot
        self.assertFalse(b._recover(LowMemory(), 101))
        b.running = False
        self.assertFalse(b._recover(LinkLost(), 200))
        b.win.snapshot.assert_not_called()

    def test_fatal_error_not_retried(self):
        self.bot.win.snapshot.side_effect = BackgroundError()
        with self.assertRaises(BackgroundError):
            self.bot._recover(StaleFrame(), 120)
