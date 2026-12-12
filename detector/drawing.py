from __future__ import annotations

import colorsys
from functools import lru_cache
from typing import Dict, Optional

import cv2
import numpy as np

from .classes import ru
from .detections import Detections

_FONT_CANDIDATES = (
    "arial.ttf", "DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)


@lru_cache(maxsize=None)
def color_for(cid: int):
    """Стабильный яркий цвет (BGR) для класса."""
    h = (cid * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def _find_font() -> Optional[str]:
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for name in _FONT_CANDIDATES:
        try:
            ImageFont.truetype(name, 12)
            return name
        except OSError:
            continue
    return None


class Painter:
    def __init__(self, names: Dict[int, str]):
        self.names = {cid: ru(n) for cid, n in names.items()}
        self._font_name = None
        self._fonts = {}
        if any(not n.isascii() for n in self.names.values()):
            self._font_name = _find_font()
            if self._font_name is None:
                print("Предупреждение: для кириллицы в подписях нужны Pillow и шрифт "
                      "(pip install pillow); подписи могут отображаться как '???'.")

    def draw(self, img: np.ndarray, det: Detections) -> np.ndarray:
        if not len(det):
            return img
        return self._draw_pil(img, det) if self._font_name else self._draw_cv(img, det)

    def _labels(self, det: Detections):
        for box, conf, cid in zip(det.xyxy.tolist(), det.conf.tolist(), det.cid.tolist()):
            yield box, f"{self.names[cid]} {conf:.2f}", color_for(cid)

    def _draw_cv(self, img, det):
        h, w = img.shape[:2]
        t = max(2, round(max(h, w) / 600))
        fs, lt = max(0.5, t * 0.3), max(1, t - 1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        for (x1, y1, x2, y2), label, c in self._labels(det):
            cv2.rectangle(img, (x1, y1), (x2, y2), c, t)
            (tw, th), bl = cv2.getTextSize(label, font, fs, lt)
            top = max(y1 - th - bl - 4, 0)
            cv2.rectangle(img, (x1, top), (x1 + tw + 4, top + th + bl + 4), c, -1)
            cv2.putText(img, label, (x1 + 2, top + th + 2), font, fs, (255, 255, 255), lt, cv2.LINE_AA)
        return img

    def _font(self, size):
        from PIL import ImageFont
        if size not in self._fonts:
            self._fonts[size] = ImageFont.truetype(self._font_name, size)
        return self._fonts[size]

    def _draw_pil(self, img, det):
        from PIL import Image, ImageDraw
        h, w = img.shape[:2]
        t = max(2, round(max(h, w) / 600))
        font = self._font(max(14, round(max(h, w) / 55)))
        # Массив остаётся в порядке BGR: цвета передаём как есть, конвертация каналов не нужна.
        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        for (x1, y1, x2, y2), label, c in self._labels(det):
            d.rectangle((x1, y1, x2, y2), outline=c, width=t)
            l, tp, r, b = d.textbbox((0, 0), label, font=font)
            tw, th = r - l, b - tp
            top = max(y1 - th - 6, 0)
            d.rectangle((x1, top, x1 + tw + 6, top + th + 6), fill=c)
            d.text((x1 + 3, top + 3 - tp), label, font=font, fill=(255, 255, 255))
        return np.array(pil)
