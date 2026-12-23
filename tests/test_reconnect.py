import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from bot.account import Accounts
from bot.bot import Bot, ConnectionLost, Screen, reconnect_button
from bot.config import ROOT, load_config
from bot.vision import save_image


class ReconnectTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((720, 1280, 3), 66, dtype=np.uint8)
        self.lines = self.enterContext(patch("bot.bot.ocr.read"))
        self.lines.return_value = [Mock(text="Подключение прервано", x=505, y=315),
                                   Mock(text="Пожалуйста, попробуй войти снова!", x=529, y=347),
                                   Mock(text="ПОВТОРНЫЙ ВХОД", x=457, y=411)]

    def test_disconnect_over_lobby(self):
        bot = Bot.__new__(Bot)
        retry, lobby = Mock(), Mock()
        retry.name = "relogin"
        retry.template.find.return_value = None
        bot.screens = [retry, lobby]
        self.assertEqual(bot._detect(self.frame), (retry, (457, 411)))
        bot.win = Mock()
        bot.win.grab.return_value = self.frame
        with self.assertRaises(ConnectionLost):
            bot._close_popup(100, 300)

    def test_leave_real_login_alone(self):
        self.lines.return_value[0].text = "Войти в Supercell ID"
        self.assertIsNone(reconnect_button(self.frame))
        self.lines.return_value[0].text = "Подключение прервано"
        self.lines.return_value[2].text = "Введите код"
        self.assertIsNone(reconnect_button(self.frame))

    def test_reload_needs_matching_title_button_and_position(self):
        self.lines.return_value = [Mock(text="Отключение из-за неактивности", x=543, y=313),
                                   Mock(text="ПЕРЕЗАГРУЗИТЬ", x=447, y=411)]
        self.assertEqual(reconnect_button(self.frame, "reload"), (447, 411))
        self.assertIsNone(reconnect_button(self.frame, "relogin"))
        self.lines.return_value[1].y = 290
        self.assertIsNone(reconnect_button(self.frame))
        self.lines.return_value[1].y = 411
        self.lines.return_value[1].text = "ПОВТОРНЫЙ ВХОД"
        self.assertIsNone(reconnect_button(self.frame))

    def interrupted_bot(self):
        self.lines.return_value = [Mock(text="Отключение из-за неактивности", x=543, y=313),
                                   Mock(text="ПЕРЕЗАГРУЗИТЬ", x=447, y=411)]
        bot = Bot.__new__(Bot)
        bot.background = False
        bot.pending_review = None
        bot.cfg = load_config()
        bot.screens = [Screen(cfg, ROOT) for cfg in bot.cfg["screens"]
                       if cfg["name"] in ("reload", "relogin", "in_match")]
        # Счётчик команд остаётся видимым за окном разрыва связи.
        bot.screens[-1].template.find = Mock(return_value=(101, 44))
        bot.running, bot.in_combat, bot.matches = True, True, 16
        bot.interrupted_match = bot.dry = bot.paused = False
        bot.last_click, bot.last_detect = {}, 99.95
        bot.win, bot.ctl, bot.combat, bot.tasks = Mock(), Mock(), Mock(), Mock()
        bot.win.grab.return_value = self.frame
        bot.learned = Mock()
        bot.learned.refresh.return_value = False
        bot._check_disk, bot._check_memory, bot._sample = Mock(), Mock(), Mock()
        bot._can_act = Mock(return_value=True)
        self.clock = self.enterContext(patch("bot.bot.time.monotonic", return_value=100.0))
        self.enterContext(patch("bot.bot.time.sleep"))
        self.enterContext(patch("bot.bot.log"))
        return bot

    def test_drop_during_combat_reloads_once_and_resumes_same_match(self):
        bot = self.interrupted_bot()
        bot.tick()
        self.assertFalse(bot.in_combat)
        bot.combat.stop.assert_called_once()
        bot.combat.step.assert_not_called()
        bot.ctl.click_now.assert_called_once_with(447, 411)
        bot.tick()
        bot.ctl.click_now.assert_called_once()
        bot.win.grab.return_value = np.zeros_like(self.frame)
        self.clock.return_value = 101.5
        bot.tick()  # старый кадр боя ещё виден при перезагрузке
        bot.combat.step.assert_not_called()
        self.clock.return_value = 105.0
        bot.tick()
        bot.combat.step.assert_called_once()
        bot.tasks.on_match_start.assert_not_called()
        self.assertEqual(bot.matches, 16)

    def test_reload_cancelled_if_dialog_disappears_or_window_loses_focus(self):
        bot = self.interrupted_bot()
        bot.win.grab.side_effect = [self.frame, np.zeros_like(self.frame)]
        bot.tick()
        bot.ctl.click_now.assert_not_called()
        bot.win.grab.side_effect = None
        bot.win.is_foreground.return_value = False
        bot.tick()
        bot.ctl.click_now.assert_not_called()

    def test_source_prefers_matching_history_but_preserves_separate_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run.py").touch()
            local = root / "accounts/1"
            shared = root / "BrawlBot/accounts/3"
            self.frame[80:90, 75:90] = 220
            for folder in (local, shared):
                folder.mkdir(parents=True)
                save_image(folder / "nick.png", self.frame[70:98, 45:135])
            (shared / "roster.json").touch()
            self.assertEqual(Accounts(root).open(lambda: self.frame), shared)
            (local / "roster.json").touch()
            self.assertEqual(Accounts(root).open(lambda: self.frame), local)
