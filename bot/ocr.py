"""Распознавание текста встроенным OCR Windows (нужен языковой пакет «Русский», он есть в русской Windows)."""
import asyncio
import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass

import cv2
import numpy as np
from winrt.windows.globalization import Language
from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
from winrt.windows.media.ocr import OcrEngine
from winrt.windows.storage.streams import DataWriter

_engine = None
_jobs = None  # очередь заданий постоянного потока распознавания, см. use_worker


@dataclass
class Line:
    text: str
    x: int  # центр строки в координатах исходной картинки
    y: int
    box: tuple  # (x1, y1, x2, y2)


def _get_engine():
    global _engine
    if _engine is None:
        _engine = OcrEngine.try_create_from_language(Language("ru"))
        if _engine is None:
            raise RuntimeError("OCR Windows без русского языка: установи языковой пакет «Русский»")
    return _engine


async def _recognize(img):
    h, w = img.shape[:2]
    writer = DataWriter()
    writer.write_bytes(bytes(cv2.cvtColor(img, cv2.COLOR_BGR2BGRA).tobytes()))
    bitmap = SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(), BitmapPixelFormat.BGRA8, w, h,
                                                    BitmapAlphaMode.PREMULTIPLIED)
    return await _get_engine().recognize_async(bitmap)


def use_worker():
    """Всё распознавание — в одном постоянном потоке. Нужно там, где текст читают разные потоки:
    OCR Windows падает с ошибкой памяти, когда поток, который с ним работал, завершился, и не читает два кадра сразу."""
    global _jobs
    _jobs = queue.Queue()
    threading.Thread(target=_work, daemon=True).start()


def _work():
    while True:
        job, args = _jobs.get()
        try:
            job.set_result(_read(*args))
        except Exception as e:
            job.set_exception(e)


def read(img, region=None, scale=2.0):
    """Строки текста на картинке BGR. region — [x1, y1, x2, y2]; мелкий игровой шрифт читается лучше,
    если увеличить картинку (scale)."""
    if _jobs is None:
        return _read(img, region, scale)
    job = Future()
    _jobs.put((job, (img, region, scale)))
    return job.result()


def _read(img, region, scale):
    x0 = y0 = 0
    if region:
        x0, y0, x1, y1 = region
        img = img[y0:y1, x0:x1]
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    result = asyncio.run(_recognize(np.ascontiguousarray(img)))
    lines = []
    for line in result.lines:
        rects = [w.bounding_rect for w in line.words]
        bx1 = min(r.x for r in rects) / scale + x0
        by1 = min(r.y for r in rects) / scale + y0
        bx2 = max(r.x + r.width for r in rects) / scale + x0
        by2 = max(r.y + r.height for r in rects) / scale + y0
        lines.append(Line(line.text, int((bx1 + bx2) / 2), int((by1 + by2) / 2),
                          (int(bx1), int(by1), int(bx2), int(by2))))
    return lines


def read_white(img, region, scale=3.0, *, min_value=190):
    """Белый текст с обводкой на цветной плашке (имена, кубки): оставить только белое, чёрным по белому."""
    x0, y0, x1, y1 = region
    crop = img[y0:y1, x0:x1]
    white = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (0, 0, min_value), (180, 70, 255))
    pad = cv2.copyMakeBorder(255 - white, 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255)
    lines = read(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), scale=scale)
    for line in lines:  # координаты обратно в исходную картинку
        line.x, line.y = line.x - 40 + x0, line.y - 20 + y0
        bx1, by1, bx2, by2 = line.box
        line.box = (bx1 - 40 + x0, by1 - 20 + y0, bx2 - 40 + x0, by2 - 20 + y0)
    return lines


def read_gold(img, region, scale=3.0):
    """Жёлтые цифры с обводкой (кубки аккаунта): оставить только их, чёрным по белому. Координаты строк — внутри рамки."""
    pad = cv2.copyMakeBorder(255 - _gold(img, region), 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255)
    return read(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), scale=scale)


def gold_digits(img, region):
    """Ширина каждой жёлтой цифры слева направо: цифры на маске не слипаются, и их можно пересчитать без OCR."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(_gold(img, region))
    return [int(s[2]) for s in sorted(stats[1:], key=lambda s: s[0]) if s[3] >= 10]


def _gold(img, region):
    x0, y0, x1, y1 = region
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (15, 40, 170), (40, 255, 255)) | cv2.inRange(hsv, (0, 0, 200), (180, 60, 255))


_LOOKALIKES = str.maketrans("ABCEHKMOPTXY", "АВСЕНКМОРТХУ")


def normalize(text):
    """Для сравнения: заглавные, ё -> е, латинские двойники кириллицы -> кириллица, без пробелов и знаков."""
    text = text.upper().replace("Ё", "Е")
    text = text.translate(_LOOKALIKES)
    return "".join(ch for ch in text if ch.isalnum())
