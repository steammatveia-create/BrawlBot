"""Проверка меню без отправки ввода в игру. Кадры BlueStacks остаются на компьютере."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from bot.config import ROOT, load_config
from bot.menu import Menu, _card_pos, _grid_prestige, _lobby_number, _same_name
from bot.roster import CARD_INTRO, Roster, card_trophies, catalog, prestige_digit, total
from bot.vision import load_image

FRAMES = ROOT / "_build" / "menu_checks"


def frame(name):
    return load_image(FRAMES / (name + ".png"))


class MenuChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.win, self.ctl = Mock(), Mock()
        self.menu = Menu(self.cfg["menu"], ROOT, self.win, self.ctl, catalog(self.cfg).values())
        self.enterContext(patch("bot.menu.log"))
        self.enterContext(patch("bot.menu.time.sleep"))
        self.enterContext(patch("bot.menu.paste"))

    def test_partial_profile_allows_confirmed_zero_in_sorted_list_only(self):
        self.menu.site_rows = {"БУЛЛ": {"name": "БУЛЛ", "prestige": 0, "trophies": 250}}
        self.menu.list_card_name = Mock(return_value="ГРОМОЖАБЫ")
        self.win.grab.return_value = np.zeros((720, 1280, 3), np.uint8)
        self.menu.locate = Mock(return_value=(500, 600))
        self.menu.wait_for = Mock(return_value=True)
        self.menu.lobby_trophies = Mock(return_value=0)
        card = dict(name="ГРОМОЖАБЫ", prestige=0, trophies=0)
        self.menu.card_info = Mock(return_value=card)
        with patch("bot.menu._card_pos", return_value=(340, 190)), \
                patch("bot.menu._grid_prestige", return_value=0) as badge:
            self.assertIsNone(self.menu._inspect_card(0, card["name"]))  # полный профиль
            self.menu.site_gap = (2, 600)
            self.assertIsNone(self.menu._inspect_card(0, card["name"], wanted=card["name"]))
            self.ctl.click.assert_not_called()
            info = self.menu._inspect_card(0, card["name"])
            self.assertEqual(self.menu._confirm_card(info), dict(card, verified=True))
            self.assertEqual(self.menu.card_info.call_count, 2)
            self.assertNotIn(card["name"], self.menu.site_rows)
            self.menu.site_gap = (1, 600)
            self.assertIsNone(self.menu._inspect_card(0, card["name"]))  # сумма не сходится
            self.menu.site_gap = (2, 600)
            badge.return_value = 1
            self.assertIsNone(self.menu._inspect_card(0, card["name"]))
            badge.return_value = 0
            self.menu.card_info.return_value = None
            self.assertIsNone(self.menu._inspect_card(0, card["name"]))

    def test_missing_card_needs_two_matching_readings(self):
        self.menu.site_rows = {"БУЛЛ": {"name": "БУЛЛ"}}
        self.menu.site_gap = (2, 600)
        self.menu.locate = Mock(return_value=(500, 600))
        card = dict(name="БЕРРИ", prestige=0, trophies=0, verified=True)
        for change in (dict(name="СКИН"), dict(trophies=7), dict(prestige=1)):
            self.menu.card_info = Mock(return_value=dict(card, **change))
            self.assertIsNone(self.menu._confirm_card(card))
        self.ctl.click.assert_not_called()

    def test_similar_names_and_skin(self):
        self.assertFalse(_same_name("", "ЭШ"))
        self.assertFalse(_same_name("БОЛТ", "БО"))
        self.assertIsNone(self.menu._identity("БО", "БОЛТ", "БО"))
        self.assertIsNone(self.menu._identity("БРОК", "БРОК", "БУЛЛ"))
        self.assertIsNone(self.menu._identity("ЛОЛА", "РОЗА"))
        self.assertEqual(self.menu._identity("ДДГ", "ДАГ", "ДАГ"), "ДАГ")
        self.assertEqual(self.menu._identity("ЭЛЬ ПРИМО", "МАЖОРДОМ"), "ЭЛЬ ПРИМО")
        self.assertEqual(self.menu._identity("8-БИТ", "8-БИТ"), "8-БИТ")
        self.assertEqual(self.menu._identity("РЭЙ", "РЭЙ"), "РЭЙ")
        self.assertIsNone(self.menu._identity("КОБАО", "КОЕМО"))

    def test_lobby_needs_more_than_one_frame(self):
        self.menu.locate = Mock(return_value=(1105, 652))
        with patch("bot.menu._lobby_number", side_effect=[72, None, 2, 72, 2, 2]):
            self.assertIsNone(self.menu.lobby_trophies())
            self.assertEqual(self.menu.lobby_trophies(), 2)

    def test_search_checks_all_catalog_names_and_positions(self):
        names = list(self.menu.names.values())
        with patch("bot.menu._card_pos", return_value=(340, 190)):
            for i, wanted in enumerate(names):
                with self.subTest(wanted=wanted):
                    other = names[i - 1]
                    pos = i % 9
                    results = [other] * 9
                    results[pos] = wanted
                    self.menu.list_card_name = lambda index, frame, results=results: results[index]
                    self.assertEqual(self.menu._search_result(None, wanted), (pos, wanted))
                    self.assertEqual(self.menu._identity(wanted, wanted, wanted), wanted)
                    self.assertIsNone(self.menu._identity(wanted, other, wanted))

    def test_exact_card_wins_and_ambiguous_result_is_rejected(self):
        with patch("bot.menu._card_pos", return_value=(340, 190)):
            for choices, wanted, expected in [
                    (["БОЛТ", "БО", "БОННИ"], "БО", (1, "БО")),
                    (["ЛУМИ"], "ЛУ", None),
                    (["ШЕИД", "ШЕЙД"], "ШЕЙД", (1, "ШЕЙД")),
                    (["ШЕИД", "ЩЕЙД"], "ШЕЙД", None),
                    (["БИТ"], "8-БИТ", (0, "БИТ"))]:
                with self.subTest(choices=choices):
                    self.menu.list_card_name = lambda i, f, choices=choices: choices[i] if i < len(choices) else ""
                    self.assertEqual(self.menu._search_result(None, wanted), expected)
        self.assertEqual(self.menu._identity("БИТ", "8-БИТ", "8-БИТ"), "8-БИТ")
        self.assertIsNone(self.menu._identity("БИТ", "ПРИВИДЕНИЕ", "8-БИТ"))
        self.assertEqual(self.menu._identity("ХЛАРРИ ИЛОРИ", "ЛАРРИ И ЛОРИ", "ЛАРРИ И ЛОРИ"), "ЛАРРИ И ЛОРИ")
        self.assertIsNone(self.menu._identity("АКИТ", "КОСМО", "КИТ"))

    def test_search_uses_distinctive_word_for_compound_names(self):
        self.menu._open_brawlers = Mock(return_value=True)
        self.menu.home = Mock()
        self.menu._clear_search = Mock()
        self.menu.locate = Mock(return_value=True)
        self.menu._inspect_card = Mock(return_value=None)
        with patch("bot.menu.paste") as paste:
            for name, term in [("ЭЛЬ ПРИМО", "ПРИМО"), ("8-БИТ", "БИТ"), ("ЛАРРИ И ЛОРИ", "ЛАРРИ"),
                               ("МИСТЕР П.", "МИСТЕР"), ("R-T", "R-T")]:
                self.menu._search_result = Mock(return_value=(1, name))
                self.menu.select_by_name(name)
                paste.assert_called_with(term)
                self.menu._inspect_card.assert_called_with(1, name, wanted=name)

    def test_skin_description_matches_only_whole_words(self):
        for intro, expected in [("Кит — звезда", "КИТ"), ("Болт всегда", "БОЛТ"), ("Лу — робот", "ЛУ")]:
            with self.subTest(intro=intro):
                info = {"name": "СКИН", "class": "support"}
                def read(frame, region, scale, intro=intro):
                    return [Mock(text=intro)] if region == CARD_INTRO else []
                with patch("bot.menu.read_card", return_value=info), patch("bot.menu.ocr.read_white", side_effect=read):
                    self.assertEqual(self.menu.card_info(None)["name"], expected)

    def test_prestige_one_does_not_change_with_animation(self):
        for height in (16, 17):
            page = np.zeros((720, 1280, 3), np.uint8)
            page[333:333+height, 55:63] = 255
            self.assertEqual(prestige_digit(page), 1)

    def test_piper_with_extra_letter_on_skin_page(self):
        info = dict(name="ПАЙПЕР Д", prestige=1, trophies=338, **{"class": "marksman"})
        with patch("bot.menu.read_card", return_value=info), patch("bot.menu.ocr.read_white") as read:
            read.side_effect = [[Mock(text="ПАЙПЕР")], [Mock(text="ПАЙПЕР")]]
            page = self.menu.card_info(self.win.grab())
        self.assertEqual(self.menu._identity("ПДИПЕР", page["name"], "ПАЙПЕР"), "ПАЙПЕР")
        self.assertEqual(total(page), 1338)

    def test_one_good_read_does_not_confirm_wrong_card(self):
        info = {"name": "ПАЙПЕР Д", "class": "marksman"}
        with patch("bot.menu.read_card", return_value=info), patch("bot.menu.ocr.read_white") as read:
            read.side_effect = [[Mock(text="ПАЙПЕР")], [Mock(text="БУЛЛ")], []]
            page = self.menu.card_info(self.win.grab())
        self.assertIsNone(self.menu._identity("ПДИПЕР", page["name"], "ПАЙПЕР"))

    def test_search_reads_both_names_from_log(self):
        self.assertEqual(self.menu._identity("ШЕИД", "ЪЩЕЙД", "ШЕЙД"), "ШЕЙД")
        for wanted, listed, title in [("ШЕЙД", "ШЕИД", "ЩЕЙД"), ("ПАЙПЕР", "ПДИПЕР", "ПАЙПЕР")]:
            with self.subTest(wanted=wanted), patch("bot.menu._card_pos", return_value=(340, 190)), \
                    patch("bot.menu._grid_prestige", return_value=0):
                self.menu._open_brawlers = Mock(return_value=True)
                self.menu.home = Mock(return_value=True)
                self.menu._clear_search = Mock()
                self.menu.wait_for = Mock(return_value=True)
                self.menu.locate = Mock(return_value=(170, 658))
                self.menu.list_card_name = lambda index, frame, listed=listed: listed if index == 0 else ""
                self.menu.card_info = Mock(return_value=dict(name=title, prestige=0, trophies=583))
                self.menu.lobby_trophies = Mock(return_value=583)
                result = self.menu.select_by_name(wanted)
                self.assertEqual((result["name"], total(result)), (wanted, 583))
                self.assertIsNone(self.menu._identity(listed, "БУЛЛ", wanted))
                self.assertIsNone(self.menu._identity(listed, "НЕЯСНО", wanted))

    def test_gift_swipes_independently_of_reward_source(self):
        from bot.bot import Bot, Screen
        bot = Bot.__new__(Bot)
        bot.win, bot.ctl = self.win, self.ctl
        bot.screens = [Screen(s, ROOT) for s in self.cfg["screens"]
                       if s["name"] in ("daily_wins", "megaquest", "holiday_gift")]
        screen = next(s for s in bot.screens if s.name == "holiday_gift")
        self.assertEqual(screen.action, "swipe")
        bot.paused, bot.running, bot.last_click = False, True, {}
        blank = np.zeros((720, 1280, 3), np.uint8)
        gift = blank.copy()
        h, w = screen.template.img.shape[:2]
        gift[368:368+h, 490:490+w] = screen.template.img
        self.assertIs(bot._detect(gift)[0], screen)
        for normal in bot.screens:
            if normal is screen:
                continue
            x, y = normal.template.region[:2]
            h, w = normal.template.img.shape[:2]
            ordinary = blank.copy()
            ordinary[y:y+h, x:x+w] = normal.template.img
            self.assertEqual(bot._detect(ordinary)[0].action, "click")
            self.assertIs(bot._detect(ordinary | gift)[0], screen)
        with patch("bot.bot.log"):
            for count in (1, 3):
                self.ctl.reset_mock()
                self.win.grab.side_effect = [gift] * count + [ordinary]
                bot._swipe_reward(screen, (218, 55))
                self.assertEqual(self.ctl.drag.call_count, count)
                self.ctl.click.assert_not_called()

    def test_swipes_continue_after_gift_changes_rarity_and_stop_on_prize(self):
        from bot.bot import Bot, Screen
        bot = Bot.__new__(Bot)
        bot.win, bot.ctl = self.win, self.ctl
        bot.screens = [Screen(s, ROOT) for s in self.cfg["screens"]
                       if s["name"] in ("holiday_gift", "daily_wins")]
        gift, daily = bot.screens
        bot.paused, bot.running, bot.last_click = False, True, {}
        header = np.zeros((720, 1280, 3), np.uint8)
        h, w = daily.template.img.shape[:2]
        header[:h, :w] = daily.template.img
        frames = []
        for hue, angle, scale in [(107, 5, 1.09), (160, 10, 1.17), (0, 16, 1.27), (23, 22, 1.36)]:
            # Меняем упаковку, оставляя золотую звезду на месте.
            hsv = cv2.cvtColor(gift.template.img, cv2.COLOR_BGR2HSV)
            wrap = (hsv[:, :, 0] >= 37) & (hsv[:, :, 0] < 91)
            hsv[wrap, 0], hsv[wrap, 2] = hue, 210
            matrix = cv2.getRotationMatrix2D((69, 83), angle, scale)
            matrix[:, 2] += (480, 365)
            box = cv2.warpAffine(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), matrix, (1280, 720))
            self.assertIs(bot._detect(box)[0], gift)
            self.assertIs(bot._detect(header | box)[0], gift)
            frames.append(header | box)
        flash = header.copy()
        flash[220:640, 380:850] = 255
        self.assertIs(bot._detect(flash)[0], daily)
        with patch("bot.bot.log"):
            self.win.grab.side_effect = frames + [flash]
            bot._swipe_reward(gift, (549, 448))
            bot._swipe_reward(gift, (549, 448))
        self.assertEqual(self.ctl.drag.call_count, len(frames))
        self.ctl.click.assert_not_called()

    def test_gift_requires_gold_at_the_face(self):
        from bot.bot import Screen
        gift = Screen(next(s for s in self.cfg["screens"] if s["name"] == "holiday_gift"), ROOT)
        value = cv2.cvtColor(gift.template.img, cv2.COLOR_BGR2HSV)[:, :, 2]
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[368:538, 490:613] = cv2.cvtColor(value, cv2.COLOR_GRAY2BGR)
        frame[270:350, 390:470] = (0, 165, 255)
        self.assertIsNone(gift.template.find(frame))

    def test_console_number_name_and_target(self):
        from console import choose_brawlers, choose_target
        roster = Mock()
        roster.recognized.return_value = [dict(name="ШЕЙД", prestige=0, trophies=250)]
        with patch("builtins.input", side_effect=["2", "1, пайпер", "0", "ошибка", "1 250"]), patch("builtins.print"):
            self.assertEqual(choose_brawlers(roster, self.cfg), ["ШЕЙД", "ПАЙПЕР"])
            self.assertEqual(choose_target(), 1250)

    def test_empty_history_shows_numbered_catalog(self):
        from console import choose_brawlers
        roster = Mock()
        roster.recognized.return_value = []
        first = sorted(catalog(self.cfg).values())[0]
        with patch("builtins.input", return_value="1,эльпримо, 8 бит"), patch("builtins.print") as output:
            self.assertEqual(choose_brawlers(roster, self.cfg), list(dict.fromkeys([first, "ЭЛЬ ПРИМО", "8-БИТ"])))
        self.assertTrue(any(f"1. {first}" in str(c) for c in output.call_args_list))

    def test_invites_only_click_confirmed_off(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        # Все три срока выключены только для друзей. Для товарищей уже выбран час.
        for x in (222, 697):
            for y in (281, 344, 407):
                cv2.circle(frame, (x, y), 17, (110, 228, 90), -1)
                cv2.circle(frame, (x, y), 12, (110, 228, 146), -1)
        cv2.circle(frame, (697, 281), 11, (50, 225, 230), -1)
        frame[560:620, 200:261] = (54, 240, 230)
        self.menu._social_visible = Mock(return_value=True)
        self.menu.click_text = Mock(return_value=True)
        self.win.grab.return_value = cv2.cvtColor(frame, cv2.COLOR_HSV2BGR)
        self.assertFalse(self.menu._apply_mutes())
        self.ctl.click.assert_called_once_with(222, 407)
        self.ctl.reset_mock()
        self.menu.click_text.reset_mock()
        for x in (222, 697):
            cv2.circle(frame, (x, 407), 11, (50, 225, 230), -1)
        self.win.grab.return_value = cv2.cvtColor(frame, cv2.COLOR_HSV2BGR)
        self.assertTrue(self.menu._apply_mutes())
        self.ctl.click.assert_not_called()
        self.menu.click_text.assert_not_called()
        self.win.grab.return_value = np.zeros_like(frame)
        self.assertFalse(self.menu._apply_mutes())
        self.ctl.click.assert_not_called()
        frame[560:620, 200:261] = 0
        frame[560:620, 280:340] = (0, 220, 230)
        self.win.grab.return_value = cv2.cvtColor(frame, cv2.COLOR_HSV2BGR)
        self.menu._apply_mutes()
        self.ctl.click.assert_called_once_with(230, 592)

    def test_modes_stop_when_scroll_no_longer_moves(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.menu.home = Mock(return_value=True)
        self.menu.click_text = Mock(return_value=True)
        self.menu._mode_frame = Mock(return_value=frame)
        self.menu.locate = Mock(return_value=None)
        self.menu._collect_new_modes()
        self.ctl.drag.assert_called_once()

    def test_modes_end_after_opening_last_new_card(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[:, 1170:] = (190, 65, 0)
        self.menu.home = Mock(return_value=True)
        self.menu.click_text = Mock(return_value=True)
        self.menu._mode_frame = Mock(return_value=frame)
        self.menu.locate = Mock(side_effect=[(621, 260), None, None])
        self.menu._collect_new_modes()
        self.ctl.click.assert_called_with(621, 260)
        self.ctl.drag.assert_not_called()

    def test_disagreeing_trophy_reads(self):
        def lines(*readings):
            return [[Mock(text=text)] for text in readings]
        with patch("bot.roster.ocr.read_white", side_effect=lines("1/1000", "161/1000", "161/1000")):
            self.assertEqual(card_trophies(None), 161)
        with patch("bot.roster.ocr.read_white", side_effect=lines("652/150", "652/150", "652/750", "", "", "")):
            self.assertIsNone(card_trophies(None))
        with patch("bot.roster.ocr.read_white", side_effect=lines("олооо", "0/1000", "0/1000")):
            self.assertEqual(card_trophies(None), 0)
        with patch("bot.roster.ocr.read_white", side_effect=lines("злооо", "злооо", "", "3/1000", "3/1000")):
            self.assertEqual(card_trophies(None), 3)

    def test_console_keeps_unknown_rows_on_disk(self):
        with tempfile.TemporaryDirectory() as path:
            roster = Roster(Path(path) / "roster.json")
            for name in ("БУЛЛ", "КОБАО", "РЭЙ"):
                roster.update(dict(name=name, prestige=0, trophies=19, verified=name == "РЭЙ"))
            before = roster.path.read_bytes()
            self.assertEqual({b["name"] for b in roster.recognized(self.cfg)}, {"БУЛЛ", "РЭЙ"})
            self.assertEqual(roster.path.read_bytes(), before)
            self.assertIsNotNone(Roster(roster.path).get("КОБАО"))

    def test_locked_page_cannot_be_accepted_from_memory(self):
        self.menu.current = "БЕРРИ"
        self.menu.list_card_name = Mock(return_value="БЕРРИ")
        self.menu.wait_for = Mock(return_value=None)
        self.menu.locate = Mock(side_effect=lambda key, _: key == "list")
        self.win.grab.return_value = np.zeros((720, 1280, 3), np.uint8)
        with patch("bot.menu._card_pos", return_value=(340, 190)), \
                patch("bot.menu.ocr.read_white", return_value=[Mock(text="РАЗБЛОКИРОВАТЬ")]):
            self.assertIsNone(self.menu._inspect_card(0, "БЕРРИ"))
        self.ctl.click.assert_called_once_with(340, 190)
        self.assertIn("БЕРРИ", self.menu.locked)
        self.assertIsNone(self.menu.select_by_name("БЕРРИ"))
        self.ctl.click.assert_called_once_with(340, 190)

    def test_reset_scrolled_list_and_refuse_filtered_result(self):
        self.menu._open_brawlers = Mock(return_value=True)
        self.menu._clear_search = Mock()
        self.menu.wait_for = Mock(return_value=True)
        self.menu.locate = Mock(side_effect=[(188, 96), None, (400, 99), None])
        self.assertTrue(self.menu.open_sorted_list())
        self.ctl.drag.assert_called_once()
        self.menu.locate.side_effect = [(400, 99), (1148, 35)]
        self.assertFalse(self.menu.open_sorted_list())
        self.menu.locate.side_effect = [(188, 96), None] * 4
        self.assertFalse(self.menu.open_sorted_list())

    def test_stale_selection_never_counts_as_success(self):
        info = dict(name="БУЛЛ", prestige=1, trophies=161)
        self.menu.locate = Mock(return_value=(170, 658))
        self.menu.card_info = Mock(return_value=dict(info, name="БРОК"))
        self.assertIsNone(self.menu._confirm_card(info))
        self.ctl.click.assert_not_called()
        self.menu.card_info.return_value = info
        self.menu.wait_for = Mock(return_value=None)
        self.assertIsNone(self.menu._confirm_card(info))
        self.menu.wait_for.return_value = (1105, 652)
        self.menu.lobby_trophies = Mock(return_value=65)
        self.assertIsNone(self.menu._confirm_card(info))
        self.assertIsNone(self.menu.current)


@unittest.skipUnless((FRAMES / "bull_results.png").exists(), "Нет локальных кадров проверки BlueStacks")
class RecordedMenus(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.win, self.ctl = Mock(), Mock()
        self.menu = Menu(cfg["menu"], ROOT, self.win, self.ctl, catalog(cfg).values())
        self.enterContext(patch("bot.menu.time.sleep"))
        self.enterContext(patch("bot.menu.log"))
        self.paste = self.enterContext(patch("bot.menu.paste"))

    def test_all_names_and_prestiges(self):
        cases = {
            "list_stable": ("ШЕЛЛИ|НИТА|КОЛЬТ|БУЛЛ|БРОК|ЭЛЬ ПРИМО|БАРЛИ|ПОКО|РОЗА", "111111120"),
            "sorted": ("РЭЙ|ЧАРЛИ|ВЕНДИ|РОЗА|ЛОЛА|БОЛТ|ПЭМ|ДЖИН|НАНИ", "000000000"),
            "descending": ("БАЙРОН|КОРДЕЛИУС|ЧЕСТЕР|ТИК|ПОКО|ВОЛЬТ|МОРТИС|ЭДГАР|НАДЖИЯ", "222221111"),
        }
        for key, (names, levels) in cases.items():
            image = frame(key)
            self.assertTrue(self.menu.locate("list", image))
            self.assertEqual(bool(self.menu.locate("sorted", image)), key == "sorted")
            for i, name in enumerate(names.split("|")):
                with self.subTest(key=key, i=i):
                    self.assertEqual(self.menu.list_card_name(i, image), name)
                    self.assertEqual(_grid_prestige(image, _card_pos(i, image)), int(levels[i]))

    def test_pages_match_list_and_total(self):
        for grid, index, name, page, expected in [
                ("bull_results", 0, "БУЛЛ", "bull", 1161),
                ("list_stable", 3, "БУЛЛ", "bull", 1161),
                ("sorted", 1, "ЧАРЛИ", "charlie", 652),
                ("descending", 4, "ПОКО", "poco", 2000)]:
            self.win.grab.side_effect = [frame(grid), frame(page), frame(page)]
            data = self.menu._inspect_card(index, name)
            self.assertEqual((data["name"], total(data)), (name, expected))

    def test_mismatch_in_prestige_rejects_card(self):
        self.win.grab.side_effect = [frame("bull_results")] + [frame("bull")] * 4
        with patch("bot.menu._grid_prestige", return_value=0):
            self.assertIsNone(self.menu._inspect_card(0, "БУЛЛ"))
        self.ctl.click.assert_called_once_with(340, 190)

    def test_search_replay_no_real_controls(self):
        current = ["lobby"]
        frames = {k: frame(k) for k in ("lobby", "list_stable", "search_open", "bull_results", "bull")}
        self.win.grab.side_effect = lambda: frames[current[0]]
        def click(x, y):
            current[0] = {(68, 337): "list_stable", (1060, 37): "search_open",
                          (340, 190): "bull", (170, 658): "lobby"}[x, y]
        self.ctl.click.side_effect = click
        self.ctl.press.side_effect = lambda _: current.__setitem__(0, "bull_results")
        self.menu.lobby_trophies = Mock(return_value=161)
        result = self.menu.select_by_name("БУЛЛ")
        self.assertEqual((result["name"], total(result)), ("БУЛЛ", 1161))
        self.assertEqual(current[0], "lobby")
        self.paste.assert_called_once_with("БУЛЛ")
        self.ctl.press.assert_called_once_with("enter")
        self.assertEqual(self.ctl.click.call_args_list, [call(68, 337), call(1060, 37),
                                                        call(340, 190), call(170, 658)])

    def test_trophy_blink_and_shifted_layouts(self):
        base = frame("lobby")
        self.assertEqual(_lobby_number(base), 2)
        for i in range(6):
            base[90:150, 530:690] = frame(f"cup{i}")
            self.assertEqual(_lobby_number(base), 2)
        for name, count in (("legunknown10", 362), ("legunknown330", 615)):
            # В архивных снимках окно было затемнено всплывающей панелью.
            base[90:150, 530:690] = cv2.convertScaleAbs(frame(name), alpha=2.5)
            self.assertEqual(_lobby_number(base), count)


if __name__ == "__main__":
    unittest.main()
