import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import HTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from bot.panel import Panel, Handler, options
from bot.practice import training
from bot.teach_learn import _learn_aim, _learn_projectile


class PanelTests(unittest.TestCase):
    def test_options_limit_and_target(self):
        data = dict(task="push", mode="duo", hero="ПАЙПЕР", target="1234", minutes="25")
        cfg, minutes = options(data)
        self.assertEqual(cfg["push"]["brawlers"], ["ПАЙПЕР"])
        self.assertEqual(cfg["push"]["target"], 1234)
        self.assertEqual(minutes, 25)
        for key, bad in [("mode","bad"), ("target","0"), ("minutes","-1"), ("hero","??")]:
            with self.assertRaises(ValueError):
                options({**data, key: bad})

    def test_panel_loopback(self):
        with HTTPServer(("127.0.0.1",0), Handler) as server:
            server.panel = Panel()
            server.timeout = 2
            def fetch(method, path, headers):
                t = threading.Thread(target=server.handle_request)
                t.start()
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                client.request(method,path, json.dumps({"action":"init"}) if method=="POST" else None, headers)
                response = client.getresponse()
                result = response.status, response.read()
                client.close()
                t.join()
                return result
            code, page = fetch("GET", "/", {})
            self.assertEqual(code,200)
            self.assertIn(server.panel.token.encode(),page)
            self.assertEqual(fetch("POST","/command",{})[0],403)
            headers = {"X-Panel":server.panel.token,"Origin":f"http://127.0.0.1:{server.server_port}"}
            status, data = fetch("POST","/command",headers)
            self.assertEqual(status,200)
            self.assertIn("ПАЙПЕР",json.loads(data)["heroes"])

    def test_only_training(self):
        with patch("bot.practice.ocr.read_white") as read:
            read.side_effect = [[SimpleNamespace(text="Выйти")],[],[]]
            self.assertFalse(training(None))
            read.side_effect = [[SimpleNamespace(text="Выйти")],[SimpleNamespace(text="Смена управления")]]
            self.assertTrue(training(None))


class TeachTests(unittest.TestCase):
    def test_bullet_needs_three_frames_and_must_not_cover_map(self):
        h = np.zeros((180,320,3), np.uint8)
        h[50:54,50:54] = (151,240,240)
        sample = SimpleNamespace(hsv=h, labels={"items":[{"cls":"projectile","box":[200,200,216,216]}]})
        colors = {}
        self.assertFalse(_learn_projectile([sample]*2,[],colors)[0])
        self.assertFalse(_learn_projectile([sample]*3,[np.full_like(h,(151,240,240))],colors)[0])
        self.assertTrue(_learn_projectile([sample]*3,[],colors)[0])
        self.assertEqual(len(colors["projectile"]),1)

    def test_aim_calibration_requires_consistent_results(self):
        sample = SimpleNamespace(frame=None, labels={"items":[{"cls":"enemy","box":[400,210,470,310]}]})
        c = SimpleNamespace(sight=SimpleNamespace(enemy_offset=65))
        colors = {}
        with patch("bot.teach_learn.look",return_value=SimpleNamespace(enemies=[(430,250,1)])):
            self.assertIsNone(_learn_aim(c,[sample]*3,colors))
            self.assertTrue(_learn_aim(c,[sample]*5,colors)[0])
            self.assertEqual(colors["enemy_offset"],75)
