"""Автономные проверки без окна BlueStacks и нажатий клавиш."""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from bot.combat import Combat
from bot.config import ROOT, load_config
from bot.layout import Fix, WALL
from bot.path import Router
from bot.loading import _progress
from bot.sight import _own_health, Sight, _ready_skills, View, _ammo_count, _health_bars, _own_from_bar
from bot.teach_learn import _compare
from bot.vision import Template


class SightTests(unittest.TestCase):
    def test_white_decoration_on_orange_wall_has_no_digit_outline(self):
        hsv = np.full((720, 1280, 3), (10, 210, 230), np.uint8)
        hsv[150:160, 800:832] = (0, 0, 248)
        self.assertEqual(list(_health_bars(hsv)), [])
        hsv[147:160, 797:835] = (0, 0, 24)
        hsv[150:160, 800:832] = (0, 0, 248)
        self.assertEqual(len(list(_health_bars(hsv))), 1)

    def test_ally_covering_health_is_not_damage(self):
        bar = np.full((7, 77, 3), (120, 110, 90), np.uint8)
        bar[:, 3:21] = (5, 210, 230)
        self.assertAlmostEqual(_own_health(bar, 69, 140, 140), 18 / 69)
        bar[:, 3:21] = (50, 210, 240)
        bar[:, 21:40] = (90, 180, 240)
        self.assertIsNone(_own_health(bar, 69, 140, 140))
        bar[:, 21:40] = 0
        bar[:, 40:70] = (50, 210, 240)
        self.assertIsNone(_own_health(bar, 69, 140, 140))

    def test_health_digits_touching_left_edge(self):
        hsv = np.zeros((720, 1280, 3), np.uint8)
        hsv[250:261, :48] = (0, 0, 250)
        hsv[261:270, :56] = (10, 210, 230)
        self.assertEqual(len(list(_health_bars(hsv))), 1)

    def test_partial_digits_at_top_edge(self):
        hsv = np.full((720, 1280, 3), (122, 130, 100), np.uint8)
        hsv[:8, 700:732] = (0, 0, 248)
        hsv[8:16, 684:748] = (10, 210, 230)
        self.assertEqual(len(list(_health_bars(hsv))), 1)

    def test_red_walls_are_not_team_warning(self):
        hsv = np.zeros((720, 1280, 3), np.uint8)
        hsv[80:112, 356:540] = hsv[80:112, 750:922] = (5, 230, 240)
        self.assertFalse(Sight._mates_down(hsv))
        hsv[88:106, 370:910] = (0, 220, 230)
        self.assertTrue(Sight._mates_down(hsv))

    def test_super_both_layouts_ignore_partial_charge_and_glowing_rim(self):
        for x, y, r in ((1040, 602, 30), (978, 572, 38)):
            with self.subTest(x=x):
                hsv = np.zeros((720, 1280, 3), np.uint8)
                cv2.circle(hsv, (x, y), r, (23, 220, 255), -1)
                self.assertNotIn("super", _ready_skills(hsv))
                cv2.circle(hsv, (x, y), r - 5, (108, 230, 225), -1)
                cv2.circle(hsv, (x, y), r // 3, (0, 0, 255), -1)
                self.assertNotIn("super", _ready_skills(hsv))
                cv2.circle(hsv, (x, y), r - 5, (21, 220, 255), -1)
                cv2.circle(hsv, (x, y), r // 3, (0, 0, 255), -1)
                self.assertEqual(_ready_skills(hsv), {"super"})

    def test_loading_needs_bar_and_percentage(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[652:682, 484:795] = (40, 100, 235)
        self.assertFalse(_progress(frame))
        for x in (600, 635):
            frame[578:616, x:x + 24] = 255
        self.assertTrue(_progress(frame))

    def test_team_colours_and_low_health(self):
        for hue, ally in [(176, False), (10, False), (25, False), (93, True)]:
            with self.subTest(hue=hue):
                hsv = np.zeros((720, 1280, 3), np.uint8)
                # Цифры над короткой полоской в области кнопки атаки.
                for x in range(1114, 1146, 8):
                    hsv[492:502, x:x + 5] = (0, 0, 250)
                hsv[501:511, 1098:1162] = (121, 112, 98)
                hsv[501:511, 1098:1114] = (hue, 210, 240)
                bar, = _health_bars(hsv)
                self.assertAlmostEqual(bar[0], 1130, delta=3)
                self.assertEqual(bar[2], ally)
                self.assertAlmostEqual(bar[3], 0.25, delta=0.05)

    def test_colour_without_digits_is_ignored(self):
        hsv = np.zeros((720, 1280, 3), np.uint8)
        hsv[310:320, 420:485] = (25, 255, 255)
        self.assertEqual(list(_health_bars(hsv)), [])

    def test_feed_on_right_is_ignored_only_when_visible(self):
        hsv = np.full((720, 1280, 3), (122, 130, 100), np.uint8)
        hsv[136:147, 1120:1152] = (0, 0, 250)
        hsv[147:156, 1104:1168] = (25, 200, 240)
        self.assertEqual(len(list(_health_bars(hsv))), 1)
        hsv[158:162, 1018:, :] = 0
        self.assertEqual(list(_health_bars(hsv)), [])

    def test_own_bar_without_nickname(self):
        hsv = np.zeros((720, 1280, 3), np.uint8)
        hsv[280:290, 624:656] = (0, 0, 255)
        hsv[290:301, 605:675] = (121, 125, 99)
        hsv[290:301, 605:621] = (10, 190, 245)
        self.assertEqual(_own_from_bar(hsv), (640, 267))
        hsv[290:301, 665:] = 0
        self.assertIsNone(_own_from_bar(hsv))

    def test_respawn_template_at_both_sizes(self):
        tpl = Template(ROOT / "templates/respawn.png", 0.55, (440, 225, 840, 320), scales=(1.12,))
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.assertIsNone(tpl.find(frame))
        for scale in (1, 1.12):
            image = cv2.resize(tpl.img, None, fx=scale, fy=scale)
            h, w = image.shape[:2]
            frame[240:240 + h, 450:450 + w] = image
            self.assertEqual(tpl.find(frame), (450 + w // 2, 240 + h // 2))

    def test_single_point_does_not_count_for_two_nearby_labels(self):
        labels = {"done": True, "items": [{"cls": "cube", "box": [100, 100, 130, 130]},
                                          {"cls": "cube", "box": [140, 100, 170, 130]}]}
        self.assertEqual(_compare(labels, View(cubes=[(132, 110)]), "cube"), (1, 1, 0))
        self.assertEqual(_compare(labels, View(cubes=[(132, 110), (100, 110)]), "cube"), (2, 0, 0))

    def test_ammo_empty_unknown_and_loaded(self):
        ammo = np.zeros((7, 72, 3), np.uint8)
        self.assertIsNone(_ammo_count(ammo))
        ammo[:] = (112, 90, 75)
        self.assertEqual(_ammo_count(ammo), 0)
        ammo[:, :44] = (11, 175, 235)
        self.assertEqual(_ammo_count(ammo), 2)


class RouteTests(unittest.TestCase):
    def test_corner_blocks_diagonal_in_both_directions(self):
        free = np.ones((5, 5), bool)
        free[1, 2] = False
        router = Router(free, cell=1)
        self.assertFalse(router._line_clear(1, 1, 3, 3))
        self.assertFalse(router._line_clear(3, 3, 1, 1))
        self.assertTrue(router._line_clear(1, 1, 1, 4))
        self.assertTrue(router._line_clear(1, 1, 1, 1))
        self.assertTrue(router._line_clear(0, 2, 4, 2))
        np.testing.assert_allclose(router.to_point((1, 1), (2, 2)), [0, 1])

    def test_escape_from_deep_gas_even_if_path_is_long(self):
        safe = np.zeros((5, 40))
        safe[:, 35:] = 1
        router = Router(np.ones_like(safe, bool), cell=1)
        direction, clearance = router.escape((1, 2), safe)
        self.assertGreater(clearance, 0)
        self.assertGreater(direction[0], 0.9)

    def test_flee_between_two_enemies_away_from_gas(self):
        safe = np.full((55, 55), 100.0)
        safe[:27, :] = 0
        router = Router(np.ones_like(safe, bool), cell=1)
        direction = router.retreat((27, 27), [(17, 27), (37, 27)], safe, 30)
        self.assertGreater(direction[1], 0.95)


class CombatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()

    def setUp(self):
        self.ctl = Mock()
        self.ctl.has.return_value = True
        self.c = Combat(dict(self.cfg["combat"]), self.ctl, ROOT)
        self.c.locator.mode = "trio"
        self.me = (640, 360)
        self.frame = np.zeros((180, 320, 3), np.uint8)
        self.c._log = Mock()

    def plan(self, view, now=10.0):
        self.c._plan(self.frame, view, self.me, self.c._health(view.hp, now), False, now)

    def test_wait_for_healing_without_losing_state_on_a_flash(self):
        view = View(me=self.me, hp=0.2, boxes=[(750, 360)])
        self.plan(view)
        self.assertEqual(self.c.mode, "heal")
        self.plan(View(hp=None, me=self.me), 10.5)
        self.assertTrue(self.c.healing)
        self.plan(View(hp=0.45, me=self.me), 11)
        self.assertTrue(self.c.healing)
        self.plan(View(hp=0.65, me=self.me, boxes=view.boxes), 12)
        self.assertEqual(self.c.mode, "loot")

    def test_no_distant_shot_while_healing_but_defend_up_close(self):
        self.c._health(0.25, 11)
        self.c._shoot(View(enemies=[(820, 360, 1)]), self.me, 11)
        self.ctl.tap.assert_not_called()
        self.c._shoot(View(enemies=[(740, 360, 1)]), self.me, 12)
        self.ctl.tap.assert_any_call("attack")

    def test_super_priority_and_cooldown(self):
        view = View(me=self.me, ammo=3, ready={"super"})
        self.c._shoot(view, self.me, 9)
        self.ctl.tap.assert_not_called()
        view.enemies = [(740, 360, 1)]
        self.c._shoot(view, self.me, 10)
        self.c._shoot(view, self.me, 10.1)
        self.ctl.tap.assert_called_once_with("super")
        self.c._shoot(view, self.me, 10.3)
        self.ctl.tap.assert_called_with("attack")

    def test_unavailable_skills_are_skipped(self):
        view = View(me=self.me, enemies=[(740, 360, 1)])
        self.c._shoot(view, self.me, 10)
        self.ctl.tap.assert_called_once_with("attack")
        self.ctl.reset_mock()
        view.ready.add("super")
        view.ammo = 0
        self.c._shoot(view, self.me, 12)
        self.ctl.tap.assert_called_once_with("super")

    def test_reload_causes_retreat_and_no_basic_attack(self):
        view = View(hp=1, me=self.me, ammo=0, enemies=[(800, 360, 0.5)])
        self.plan(view)
        self.assertEqual(self.c.mode, "flee")
        self.c._shoot(view, self.me, 10)
        self.assertNotIn(unittest.mock.call("attack"), self.ctl.tap.call_args_list)

    def test_gas_overrides_charge_and_healing(self):
        self.c.cfg["charge_turn"] = 0.7
        self.c.direction, self.c.turned_at = ("left",), 9.9
        self.frame[:, :155] = cv2.cvtColor(np.uint8([[[55, 100, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        self.plan(View(me=self.me, hp=0.20, enemies=[(520, 360, 1)]))
        self.assertEqual(self.c.mode, "gas")
        self.assertIn("right", self.c.direction)

    def test_ally_reappearance_requires_confirmation(self):
        self.c._watch_team(View(mates_down=True), 5)
        ally = View(mates=[(480, 310)])
        self.c._watch_team(ally, 6)
        self.c._watch_team(View(), 6.1)
        self.c._watch_team(ally, 7)
        self.assertGreater(self.c.alone_until, 7)
        self.c._shoot(View(enemies=[(680, 360, 0.3)]), self.me, 7)
        self.ctl.tap.assert_not_called()
        self.c._watch_team(ally, 7.6)
        self.assertEqual(self.c.alone_until, 0)

    def test_autoaim_does_not_fire_into_wall_manual_can_pick_another_enemy(self):
        self.c.walls = np.zeros((180, 320), bool)
        self.c.walls[:, 171:183] = True
        view = View(enemies=[(770, 360, 0.1), (640, 540, 0.5)])
        self.c._shoot(view, self.me, 10)
        self.ctl.tap.assert_not_called()
        self.c.cfg["aim"] = True
        self.c._shoot(view, self.me, 11)
        self.ctl.aim.assert_any_call("attack", self.me, (640, 540), 0.12)

    def test_map_wall_and_thrower(self):
        cells = np.zeros((60, 60), np.uint8)
        cells[30, 32] = WALL
        self.c.fix = Fix("test", (30, 30), cells)
        a = self.c.fix.to_screen((30.5, 30.5))
        b = self.c.fix.to_screen((34.5, 30.5))
        self.assertFalse(self.c._clear_shot(a, b))
        self.c.cfg["over_walls"] = True
        self.assertTrue(self.c._clear_shot(a, b))

    def test_no_movement_in_spectator_view_until_return(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        with patch.object(self.c.sight, "look", side_effect=[View(respawn=True), View(), View(me=self.me)]):
            self.c.step(frame)
            self.ctl.reset_mock()
            self.c.step(frame)
            self.assertEqual(self.ctl.mock_calls, [])
            self.assertEqual(self.c.mode, "respawn")
            self.c.step(frame)
            self.assertFalse(self.c.awaiting_return)

    def test_confirm_short_bar_under_player_and_offscreen_target(self):
        self.c.cfg["attack_range"] = 480
        for i, target in enumerate([(639, 412, 0.078), (860, 739, 0.09)]):
            view = View(me=self.me, enemies=[target])
            self.ctl.reset_mock()
            self.c._shoot(view, self.me, 10 + i)
            self.ctl.tap.assert_not_called()
            self.c._shoot(view, self.me, 10.1 + i)
            self.ctl.tap.assert_called_once_with("attack")

    def test_respawn_clears_old_decisions(self):
        self.c._health(0.1, 10)
        self.c.alone_until = 60
        with patch.object(self.c.sight, "look", return_value=View(respawn=True)):
            self.c.step(np.zeros((720, 1280, 3), np.uint8))
        self.ctl.release_all.assert_called_once()
        self.assertFalse(self.c.healing)
        self.assertEqual(self.c.alone_until, 0)
        self.ctl.tap.assert_not_called()


if __name__ == "__main__":
    unittest.main()
