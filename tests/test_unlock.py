import unittest
from unittest.mock import Mock, patch

from bot.menu import Menu


class UnlockTests(unittest.TestCase):
    @patch("bot.menu.time.sleep")
    def test_skip_unlock_without_clicking(self, sleep):
        menu = Menu.__new__(Menu)
        menu.win, menu.ctl = Mock(), Mock()
        menu.locate = Mock(side_effect=[(791, 99), (267, 99), (267, 99)])
        self.assertEqual(menu._align_list(), (267, 99))
        self.assertEqual(menu._align_list(), (267, 99))
        menu.ctl.drag.assert_called_once_with(1040, 380, 645, 380)
        menu.ctl.click.assert_not_called()

    @patch("bot.menu.time.sleep")
    def test_skip_is_bounded(self, sleep):
        menu = Menu.__new__(Menu)
        menu.win, menu.ctl = Mock(), Mock()
        menu.locate = Mock(return_value=(791, 99))
        self.assertIsNone(menu._align_list())
        self.assertEqual(menu.ctl.drag.call_count, 2)
