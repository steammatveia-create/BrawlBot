import unittest
from unittest.mock import Mock, patch
from bot.menu import Menu


class TrioTests(unittest.TestCase):
    @patch("bot.menu.time.sleep")
    def test_cover_then_confirm_title(self, sleep):
        m = Menu.__new__(Menu)
        m.ctl = Mock()
        m._mode_frame = Mock(return_value=object())
        m._covered_mode = Mock(return_value=(203, 387))
        m._showdown_pos = Mock(side_effect=[None, None, (210, 331)])
        self.assertTrue(m._click_showdown_card())
        self.assertEqual([c.args for c in m.ctl.click.call_args_list], [(203, 387), (210, 331)])
        m.ctl.drag.assert_not_called()

    @patch("bot.menu.time.sleep")
    def test_missing_frame_during_transition(self, sleep):
        m = Menu.__new__(Menu)
        m.ctl = Mock()
        m._mode_frame = Mock(side_effect=[None, object()])
        m._showdown_pos = Mock(side_effect=[None, (690, 331)])
        self.assertTrue(m._click_showdown_card())
        m.ctl.click.assert_called_once_with(690, 331)
