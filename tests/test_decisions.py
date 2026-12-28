"""Offline tests for tactical timing, route equivalence and the optional x64 module."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bot import arena, review
from bot.combat import Combat, GAS_MARGIN
from bot.config import ROOT, load_config
from bot.path import Router
from bot.sight import View


class Decisions(unittest.TestCase):
    def setUp(self):
        self.c = Combat(load_config()["combat"], Mock(), ROOT)
        self.me = (640, 360)
        self.view = View(me=self.me, hp=1., ammo=3)
        self.assertTrue(self.c._replan_due(self.view, 10., False))

    def due(self, offset):
        return self.c._replan_due(self.view, 10. + offset, False)

    def test_react_to_contact_rush_ammo_and_second_opponent(self):
        self.view.enemies = [(1190, 360, 1.)]
        self.assertFalse(self.due(.01))
        self.view.enemies = [(840, 360, 1.)]
        self.assertTrue(self.due(.04))
        self.assertFalse(self.due(.06))
        self.view.enemies = [(745, 360, 1.)]
        self.assertTrue(self.due(.08))
        self.view.ammo = 0
        self.assertTrue(self.due(.12))
        self.view.enemies.append((550, 360, .8))
        self.assertTrue(self.due(.16))
        self.assertFalse(self.due(.19))
        self.assertEqual(self.c.urgent_plans, 4)
        self.assertTrue(self.due(.28))
        self.c.reset()
        self.assertEqual(self.c.urgent_plans, 0)

    def test_do_not_cancel_dodge_or_react_to_lag(self):
        self.view.enemies = [(670, 360, 1.)]
        self.view.lag = True
        self.assertFalse(self.due(.04))
        self.view.lag = False
        self.c.dodge_until = 10.12
        self.assertFalse(self.due(.08))
        self.assertTrue(self.due(.13))
        self.c.incoming = [(0.1, 50, 0, -500, 0)]
        self.assertTrue(self.due(.14))

    def test_dodge_checks_route_not_only_destination(self):
        mask = np.zeros((50, 50), bool)
        self.c.clearance = np.full(mask.shape, 100.)
        self.assertEqual(self.c._dodge_path(mask, (25, 25), 1, 0), (35, 25))
        mask[26, 30] = True
        self.assertIsNone(self.c._dodge_path(mask, (25, 25), 1, 0))
        mask.fill(False)
        self.c.clearance[25, 31] = GAS_MARGIN - 1
        self.assertIsNone(self.c._dodge_path(mask, (25, 25), 1, 0))
        self.assertIsNone(self.c._dodge_path(mask, (3, 3), -1, 0))

    def test_motion_changes_on_first_danger_frame(self):
        c = self.c
        c.locator.atlas = None
        c.locator.next_at = float("inf")
        c.locator.update = Mock(return_value=None)
        c._log = Mock()
        c.sight.look = Mock(return_value=self.view)
        c.motion.update = Mock(return_value=[])
        c.direction = ("right",)
        c.wiggle_at = 20
        self.view.ammo = 0
        self.view.enemies = [(720, 360, 1.)]
        with patch("bot.combat.time.monotonic", return_value=10.04):
            c.step(np.zeros((720, 1280, 3), np.uint8), 10.03)
        self.assertEqual(c.mode, "flee")
        self.assertIn("left", c.direction)
        self.assertEqual(c.urgent_plans, 1)
        self.assertEqual(len(c.plan_ms), 1)

    def test_review_reports_timings_and_resets(self):
        c = self.c
        c.started = 1.
        c.plan_ms = list(range(1, 21))
        c.urgent_plans = 3
        with patch("bot.review.log"):
            recorded = review.finish(c, 8.)["planning"]
        self.assertEqual(recorded, dict(count=20, mean_ms=10.5, p95_ms=19, urgent=3))
        c.reset()
        self.assertEqual(c.plan_ms, [])

    def test_no_accelerator_still_routes_around_wall(self):
        free = np.ones((3, 4), bool)
        free[1, 1] = False
        with patch.object(arena, "_lib", None):
            route = Router(free, cell=1).route((0, 1), (3, 1))
        self.assertEqual(route[-1], (3, 1))
        self.assertNotIn((1, 1), route)


@unittest.skipUnless(arena.available(), "Build the optional x64 module to run equivalence tests")
class NativeEquivalence(unittest.TestCase):
    def test_same_distances_and_predecessors(self):
        rng = np.random.default_rng(119)
        for shape in [(1, 1), (1, 60), (60, 1), (17, 23), (60, 106)]:
            for fraction in (0., .05, .28, .58):
                free = (rng.random(shape) >= fraction)[:, ::-1]
                start = (shape[1]//2, shape[0]//2)
                free[start[1], start[0]] = True
                dist, prev = arena.flood(free, start)
                router = Router(free, 1)
                with patch.object(arena, "_lib", None):
                    router._flood(start)
                np.testing.assert_array_equal(dist, router.dist)
                np.testing.assert_array_equal(prev, router.prev)

    def test_hidden_pixels_agree_at_borders_and_on_strided_buffers(self):
        rng = np.random.default_rng(20)
        c = Combat.__new__(Combat)
        for shape in [(1, 15), (42, 1), (20, 30), (180, 320)]:
            visible = (rng.random(shape) > .5)[::-1]
            c._hidden = Mock(return_value=~visible)
            pixels = (rng.random(shape) < .4)[:, ::-1]
            for mask in (pixels, pixels.astype(np.uint8)*255):
                with patch.object(arena, "_lib", None):
                    reference = c._fill_hidden(mask, None)
                fast = c._fill_hidden(mask, None)
                self.assertEqual(fast.dtype, reference.dtype)
                np.testing.assert_array_equal(fast, reference)
