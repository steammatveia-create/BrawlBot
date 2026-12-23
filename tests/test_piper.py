import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from bot.combat import Combat
from bot.config import ROOT, load_config
from bot.review import place_from_text, save, summary
from bot.sight import View
from bot.trajectory import Motion, candidates, PROJECTILES, dodge_score


class MotionTest(unittest.TestCase):
    def sequence(self, xs, y=360, shift=0):
        tracker = Motion()
        tracker.shift = shift, 0
        return [tracker.track([(x, y)], (640, 360), 0.05) for x in xs]

    def test_incoming_requires_two_displacements(self):
        a,b,c = self.sequence([900, 855, 810])
        self.assertFalse(a or b)
        self.assertAlmostEqual(c[0][0], 170/900)
        self.assertGreater(dodge_score((0,1), c), dodge_score((1,0), c))

    def test_passing_receding_stationary_and_pan(self):
        self.assertFalse(any(self.sequence([900, 855, 810], 430)))
        self.assertFalse(any(self.sequence([810, 855, 900])))
        self.assertFalse(any(self.sequence([750, 750, 750])))
        self.assertFalse(any(self.sequence([900, 855, 810], shift=-45)))

    def test_projectile_filter(self):
        h = np.zeros((180,320,3), np.uint8)
        for p in [(206,90),(160,90),(250,74)]:
            cv2.circle(h,p,3,(176,230,250),-1)
        points = candidates(h,(640,360),[(1000,360,1)],PROJECTILES)
        self.assertEqual(len(points),1)
        self.assertAlmostEqual(points[0][0],825,delta=2)


class PiperTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.c = Combat(cfg["combat"], Mock(), ROOT, cfg["classes"], cfg["brawlers"])
        self.c.set_brawler("ПАЙПЕР","unknown")
        self.c.locator.atlas = None
        self.me = (640,360)
        self.small = np.zeros((180,320,3),np.uint8)
        self.ctl = self.c.ctl

    def test_no_dive_or_wasted_super_and_ammo(self):
        view = View(me=self.me,enemies=[(1000,360,1)],ammo=1,ready={"super","gadget"})
        self.c._shoot(view,self.me,10)
        self.ctl.aim.assert_not_called()
        self.ctl.tap.assert_not_called()
        view.enemies.append((1020,360,.14))
        self.c._shoot(view,self.me,11)
        self.ctl.aim.assert_called_once_with("attack",self.me,(1020,360),.10)

    def test_escape_opposite_and_no_landing_in_gas(self):
        v = View(me=self.me,enemies=[(720,360,1)],ammo=0,ready={"super"})
        self.c._plan(self.small,v,self.me,1.,False,9)
        self.c._shoot(v,self.me,10)
        action,_,destination,_ = self.ctl.aim.call_args.args
        self.assertEqual(action,"super")
        self.assertLess(destination[0],640)
        self.c.clearance.fill(1)
        self.assertIsNone(self.c._landing(self.me,v.enemies))

    def test_tracking_camera_and_reversal(self):
        self.c._lead([(900,330,1)],10)
        e = (900,340,1)
        self.c.motion.shift = (0,10)
        self.assertEqual(self.c._lead([e],10.1)[id(e)],(0,0))
        self.c.motion.shift = (0,0)
        e = (900,350,1)
        self.assertGreater(self.c._lead([e],10.2)[id(e)][1],10)
        e = (900,340,1)
        self.assertTrue(-10 < self.c._lead([e],10.3)[id(e)][1] <= 0)

    def test_thin_wall_blocks_long_shot(self):
        self.c.walls = np.zeros((180,320),bool)
        self.c.walls[80:100,194:199] = True
        self.assertFalse(self.c._clear_shot(self.me,(1040,360)))

    def test_safe_dodge_is_lateral(self):
        self.c.incoming=[(.20,180,0,-900,0)]
        self.c._plan(self.small,View(me=self.me),self.me,1.,False,10)
        self.assertIn(self.c.direction,[("down",),("up",)])
        self.assertEqual(self.c.counts["dodge"],1)

    def test_duplicate_and_stale_frame(self):
        frame = np.zeros((720,1280,3),np.uint8)
        with patch("bot.combat.time.monotonic",return_value=10), patch.object(self.c.sight,"look",return_value=View(me=self.me)) as look:
            self.c.step(frame,9.98)
            self.c.step(frame,9.98)
            self.c.step(frame,9.1)
            look.assert_called_once()
            self.ctl.release_all.assert_called_once()

    def test_switch_hero(self):
        self.c.set_brawler("БОЛТ","tank")
        self.assertFalse(self.c.cfg["aim"])
        self.assertNotIn("escape_super",self.c.cfg)
        self.c.set_brawler("БРОК","marksman")
        self.assertGreater(self.c.cfg["keep_distance"],250)


class ReviewTests(unittest.TestCase):
    def test_place_requires_context(self):
        self.assertEqual(place_from_text("Место: З", "trio"), 3)
        self.assertEqual(place_from_text("Твоя команда лучше всех!", "trio"),1)
        self.assertIsNone(place_from_text("Место: 7", "trio"))
        self.assertIsNone(place_from_text("7 из 10", "solo"))

    def test_unknown_does_not_count_as_loss(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            for place in [1,2,None]:
                save(folder,dict(name="ПАЙПЕР", seconds=120, actions={},risks={},place=place))
            save(folder,dict(name="ПАЙПЕР", gain=10,elapsed=360))
            result = summary(folder)
            self.assertEqual(result["wins"],50)
            self.assertEqual(result["average"],1.5)
            self.assertEqual(result["rate"],100)
