"""Фоновый режим без запуска BlueStacks и без ввода в рабочий стол."""
import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from bot.background import AndroidWindow, BackgroundError, SERVER, SERVER_SHA256, endpoint
from bot.config import load_config, set_background
from bot.menu import Menu
from bot.touch import TouchControls


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.win = Mock(width=1280, height=720)
        self.ctl = TouchControls(self.win, load_config()["keys"])
        self.enterContext(patch("bot.touch.time.sleep"))
        self.enterContext(patch("bot.menu.log"))
        for fn in ("bot.controls.win32api.SetCursorPos", "bot.controls.win32api.mouse_event",
                   "bot.controls.pydirectinput.keyDown", "bot.controls.pydirectinput.keyUp",
                   "bot.controls.pydirectinput.press", "bot.menu.paste"):
            self.enterContext(patch(fn, side_effect=AssertionError("Ввод в Windows")))

    def test_move_and_shoot_use_separate_fingers(self):
        c = self.ctl
        c.hold(["up", "right"])
        c.aim("attack", (640, 360), (720, 340))
        self.assertEqual(list(c.pointers), [0])
        c.release_all()
        events = [struct.unpack(">BBQiiHHHII", call.args[0]) for call in self.win.send.call_args_list]
        self.assertEqual([(e[1], e[2]) for e in events],
                         [(0, 0), (2, 0), (0, 1), (2, 1), (2, 1), (2, 1), (1, 1), (1, 0)])
        self.assertFalse(c.pointers)
        self.assertFalse(c.held)

    def test_android_menu_does_not_send_windows_input(self):
        c = self.ctl
        c.press("esc")
        c.press("enter")
        c.click(111, 200)
        c.drag(180, 400, 180, 180)
        c.hold_at(160, 70, 2)
        c.tap("gadget")
        c.type_text("R-T")
        self.assertFalse(c.pointers)
        self.assertTrue(self.win.send.call_args.args[0].endswith(b"R-T"))

    def test_search_uses_screen_keyboard_and_restores_layout(self):
        menu = Menu.__new__(Menu)
        menu.ctl, menu.win, menu.locked = self.ctl, self.win, set()
        menu.cfg = {"search_button": (1060, 37)}
        menu._open_brawlers = menu.home = menu._clear_search = menu.locate = Mock(return_value=True)
        menu._search_result = Mock(return_value=(0, "ПАЙПЕР"))
        menu._inspect_card = Mock(return_value=None)
        menu._confirm_card = Mock(return_value=None)
        with patch("bot.touch.keyboard_layout", side_effect=["en", "ru", "ru"]):
            menu.select_by_name("ПАЙПЕР")
        down = [struct.unpack(">BBQiiHHHII", call.args[0])[3:5] for call in self.win.send.call_args_list
                if call.args[0][:2] == b"\x02\x00"]
        self.assertEqual(down.count((300, 688)), 2)
        self.assertEqual(len(down), 9)  # поиск, переключение, шесть букв, возврат

    def test_unknown_keyboard_stops_instead_of_pasting(self):
        self.win.grab.return_value = np.zeros((720, 1280, 3), np.uint8)
        with self.assertRaises(BackgroundError):
            self.ctl.type_text("ПАЙПЕР")
        self.win.send.assert_not_called()

    def test_stale_video_blocks_touch_but_allows_release(self):
        window = AndroidWindow("BlueStacks", "HD-Player")
        window.check_game = Mock()
        window.control = Mock()
        window.latest = (-100, object())
        with self.assertRaises(BackgroundError):
            window.send(b"down")
        window.send(b"up", release=True)
        window.control.sendall.assert_called_once_with(b"up")
        self.assertIsNone(window._sct)

    def test_no_input_if_android_has_switched_apps(self):
        window = AndroidWindow("BlueStacks", "HD-Player")
        window.serial, window.control = "127.0.0.1:5555", Mock()
        with patch("bot.background._stream") as stream:
            stream.return_value.__enter__.return_value.recv.side_effect = [b"u0 other.app/Activity", b""]
            with self.assertRaises(BackgroundError):
                window.send(b"down")
        window.control.sendall.assert_not_called()

    def test_background_choice_is_local_and_persistent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "config.yaml"
            path.write_text("{}", encoding="utf-8")
            self.assertFalse(load_config(path).get("background"))
            for value in (True, False):
                set_background(value, root)
                self.assertIs(load_config(path)["background"], value)
            self.assertEqual(path.read_text(encoding="utf-8"), "{}")

    def test_only_local_instance_port_and_pinned_server(self):
        self.assertEqual(hashlib.sha256(SERVER.read_bytes()).hexdigest(), SERVER_SHA256)
        with tempfile.TemporaryDirectory() as folder, patch("bot.background._data_dir", return_value=Path(folder)):
            path = Path(folder) / "bluestacks.conf"
            for value in ("0", "99999", "example.org:5555", "5557"):
                path.write_text(f'bst.enable_adb_access="1"\nbst.instance.Pie64.status.adb_port="{value}"')
                if value == "5557":
                    self.assertEqual(endpoint("Pie64"), "127.0.0.1:5557")
                else:
                    with self.assertRaises(BackgroundError):
                        endpoint("Pie64")
            path.write_text('bst.enable_adb_access="0"\nbst.instance.Pie64.adb_port="5555"')
            with self.assertRaises(BackgroundError):
                endpoint("Pie64")
