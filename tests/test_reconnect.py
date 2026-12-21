import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from bot.account import Accounts
from bot.bot import Bot, ConnectionLost, reconnect_button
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
