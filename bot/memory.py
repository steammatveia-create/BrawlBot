"""Сколько памяти свободно. В ночь на 30.10 память у системы кончилась: бот и BlueStacks упали, а потом завис
весь компьютер. Поэтому память проверяется, пока не поздно."""
import ctypes
from ctypes import wintypes

import win32api
import win32con
import win32process

GB = 1024 ** 3


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def system_free():
    """(свободно оперативной памяти, свободно всего вместе с файлом подкачки) в ГБ."""
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPhys / GB, status.ullAvailPageFile / GB


def top_processes(count=5):
    """Какие программы заняли больше всего памяти: строка для лога."""
    found = []
    for pid in win32process.EnumProcesses():
        try:
            handle = win32api.OpenProcess(win32con.PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            size = win32process.GetProcessMemoryInfo(handle)["PagefileUsage"] / GB
            name = win32process.GetModuleFileNameEx(handle, 0).rsplit("\\", 1)[-1]
            found.append((size, name))
        except Exception:  # системный процесс или уже закрылся
            continue
    found.sort(reverse=True)
    return ", ".join(f"{name} {size:.1f} ГБ" for size, name in found[:count])


def process_gb(pid=None):
    """Сколько памяти занял процесс, ГБ. Без pid — этот процесс. 0, если процесс не открыть."""
    try:
        if pid is None:
            handle = win32api.GetCurrentProcess()
        else:
            handle = win32api.OpenProcess(win32con.PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        return win32process.GetProcessMemoryInfo(handle)["PagefileUsage"] / GB
    except Exception:  # процесс уже закрылся
        return 0.0
