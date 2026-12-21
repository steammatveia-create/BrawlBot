"""Раскладка клавиш BlueStacks для Brawl Stars: читаем выбранную схему управления и берём из неё клавиши,
чтобы на другом компьютере бот работал, даже если там раскладку меняли.
Кнопки игры узнаём по положению на экране (в процентах), как их хранит BlueStacks."""
import json
import winreg
from pathlib import Path

from .log import log

# (x %, y %) кнопок игры и как они называются у бота; допуск — 6% по каждой оси
TAPS = {"attack": (88.5, 73.0), "super": (77.7, 81.3), "hypercharge": (75.3, 92.3)}
SKILLS = {"aim_attack": (89.4, 73.0), "aim_super": (78.2, 80.8), "gadget": (86.0, 91.3)}
NEAR = 6.0
KEY_NAMES = {"Space": "space", "Shift": "shift", "LeftShift": "shift", "MouseRButton": "rbutton",
             "Tab": "tab", "Escape": "esc", "Return": "enter"}


def _data_dir():
    for key in (r"SOFTWARE\BlueStacks_nxt", r"SOFTWARE\WOW6432Node\BlueStacks_nxt"):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                return Path(winreg.QueryValueEx(k, "UserDefinedDir")[0])
        except OSError:
            continue
    return Path(r"C:\ProgramData\BlueStacks_nxt")


def _key(name):
    if not name:
        return None
    return KEY_NAMES.get(name, name.lower() if len(name) == 1 or name.startswith("F") else None)


def _close(control, point):
    return abs(control.get("X", -99) - point[0]) <= NEAR and abs(control.get("Y", -99) - point[1]) <= NEAR


def read_keys():
    """Клавиши из выбранной схемы BlueStacks для Brawl Stars: {действие: клавиша}. Пусто, если не нашли."""
    base = _data_dir() / "Engine" / "UserData" / "InputMapper"
    for path in (base / "UserFiles" / "com.supercell.brawlstars.cfg", base / "com.supercell.brawlstars.cfg"):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        schemes = data.get("ControlSchemes", [])
        scheme = next((s for s in schemes if s.get("Selected")), schemes[0] if schemes else None)
        if not scheme:
            continue
        keys = {}
        for c in scheme.get("GameControls", []):
            kind = c.get("Type")
            if kind == "Dpad" and c.get("KeyUp"):
                if c.get("X", 0) < 50:  # джойстик движения — слева
                    keys.update(up=_key(c["KeyUp"]), down=_key(c["KeyDown"]),
                                left=_key(c["KeyLeft"]), right=_key(c["KeyRight"]))
            elif kind == "Tap" and c.get("Key"):
                for action, point in TAPS.items():
                    if _close(c, point):
                        keys.setdefault(action, _key(c["Key"]))
            elif kind == "MOBASkill" and c.get("KeyActivate"):
                for action, point in SKILLS.items():
                    if _close(c, point):
                        keys.setdefault(action, _key(c["KeyActivate"]))
        keys = {k: v for k, v in keys.items() if v}
        if keys:
            log("Клавиши из BlueStacks (схема «%s»): %s" % (scheme.get("Name", "?"),
                                                          ", ".join(f"{k}={v}" for k, v in keys.items())))
        return keys
    log("Раскладку BlueStacks прочитать не удалось — беру клавиши из config.yaml")
    return {}
