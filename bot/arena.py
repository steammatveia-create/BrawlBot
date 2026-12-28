"""Необязательный ускоритель для Windows x64. Без него остаётся алгоритм Python."""
import ctypes as ct
from pathlib import Path

import numpy as np


def _load():
    path = Path(__file__).resolve().parent / "native" / "arena.dll"
    if not path.is_file():
        return None
    try:
        lib = ct.CDLL(str(path))
        image = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags="C_CONTIGUOUS")
        work = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags=("C_CONTIGUOUS", "WRITEABLE"))
        lib.arena_flood_v1.argtypes = [ct.c_int, ct.c_int, ct.c_int, image, work, work, work]
        lib.arena_flood_v1.restype = None
        lib.arena_fill_v1.argtypes = [ct.c_int, ct.c_int, image, image, image, ct.c_ubyte]
        lib.arena_fill_v1.restype = None
        return lib
    except (AttributeError, OSError):
        return None


_lib = _load()


def available():
    return _lib is not None


def flood(free, start):
    if _lib is None or not 0 < free.size <= 2**26 or free.dtype != np.bool_:
        return None
    h, w = free.shape
    x, y = map(int, start)
    if not (0 <= x < w and 0 <= y < h):
        return None
    dist = np.full(free.size, -1, np.int32)
    prev = np.full_like(dist, -1)
    queue = np.empty_like(dist)
    _lib.arena_flood_v1(w, h, y*w+x, np.ascontiguousarray(free).view(np.uint8), dist, prev, queue)
    return dist.reshape(h, w), prev


def fill(mask, visible):
    if (_lib is None or mask.dtype not in (np.bool_, np.uint8) or visible.dtype != np.bool_
            or mask.shape != visible.shape or not 0 < mask.size <= 2**26):
        return None
    h, w = mask.shape
    out = np.zeros((h, w), np.uint8)
    _lib.arena_fill_v1(w, h, np.ascontiguousarray(mask).view(np.uint8),
                       np.ascontiguousarray(visible).view(np.uint8), out, 1 if mask.dtype == np.bool_ else 255)
    return out.view(mask.dtype)
