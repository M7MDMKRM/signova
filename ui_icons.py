"""Crisp 18px Feather-style line icons rendered via supersampled Pillow vector paths."""

from __future__ import annotations

import customtkinter as ctk
from PIL import Image, ImageDraw

SCALE = 4  # 4x supersampling for clean anti-aliased strokes


def _canvas(size: int) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    px = size * SCALE
    img = Image.new("RGBA", (px, px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    return img, draw, px


def _stroke(size: int) -> int:
    return max(4, round(1.6 * SCALE))


def _s(val: float) -> float:
    return val * SCALE


def render_icon(name: str, color: str = "#1A1A1A", size: int = 18) -> ctk.CTkImage:
    """Render a named Feather-style line icon at `size`x`size` logical pixels."""
    img, d, _ = _canvas(size)
    w = _stroke(size)
    k = size / 24.0  # Normalize coordinates from a 24x24 viewBox

    def p(x: float, y: float) -> tuple[float, float]:
        return (_s(x * k), _s(y * k))

    def line(x1: float, y1: float, x2: float, y2: float) -> None:
        d.line([p(x1, y1), p(x2, y2)], fill=color, width=w)

    def rect(x1: float, y1: float, x2: float, y2: float, r: float = 2.0) -> None:
        d.rounded_rectangle([p(x1, y1), p(x2, y2)], radius=_s(r * k), outline=color, width=w)

    def ellipse(x1: float, y1: float, x2: float, y2: float) -> None:
        d.ellipse([p(x1, y1), p(x2, y2)], outline=color, width=w)

    if name == "video":
        rect(2, 6, 15, 18, r=2)
        d.polygon([p(15, 10), p(22, 6.5), p(22, 17.5), p(15, 14)], outline=color, width=w)
    elif name == "video-off":
        rect(2, 6, 15, 18, r=2)
        d.polygon([p(15, 10), p(22, 6.5), p(22, 17.5), p(15, 14)], outline=color, width=w)
        line(3, 3, 21, 21)
    elif name == "face":
        ellipse(3, 3, 21, 21)
        line(9, 9, 9.5, 9)
        line(14.5, 9, 15, 9)
        d.arc([p(8, 11), p(16, 17)], start=15, end=165, fill=color, width=w)
    elif name == "hand":
        # Stylized open palm (wrist + 4 fingers + thumb)
        line(8, 13, 8, 5)
        line(11, 12, 11, 3.5)
        line(14, 12, 14, 4.5)
        line(17, 13, 17, 7)
        line(5, 12, 8, 16)
        d.arc([p(7.5, 11), p(17.5, 21)], start=0, end=180, fill=color, width=w)
    elif name == "pose":
        ellipse(10, 3, 14, 7)
        line(12, 7, 12, 15)
        line(6, 10, 18, 10)
        line(12, 15, 8, 21)
        line(12, 15, 16, 21)
    elif name == "mirror":
        line(12, 3, 12, 21)
        d.polygon([p(9, 7), p(4, 12), p(9, 17)], outline=color, width=w)
        d.polygon([p(15, 7), p(20, 12), p(15, 17)], outline=color, width=w)
    elif name == "volume":
        d.polygon([p(3, 9), p(7, 9), p(12, 5), p(12, 19), p(7, 15), p(3, 15)], outline=color, width=w)
        d.arc([p(14, 8), p(18, 16)], start=-55, end=55, fill=color, width=w)
        d.arc([p(16.5, 5.5), p(21.5, 18.5)], start=-55, end=55, fill=color, width=w)
    elif name == "trash":
        line(4, 6, 20, 6)
        line(9, 6, 9, 4)
        line(15, 6, 15, 4)
        line(9, 4, 15, 4)
        rect(6, 6, 18, 20, r=1.5)
        line(10, 10, 10, 16)
        line(14, 10, 14, 16)
    elif name == "record":
        ellipse(3, 3, 21, 21)
        d.ellipse([p(8.5, 8.5), p(15.5, 15.5)], fill=color)
    elif name == "database":
        ellipse(5, 3, 19, 8)
        line(5, 5.5, 5, 18.5)
        line(19, 5.5, 19, 18.5)
        d.arc([p(5, 10), p(19, 15)], start=0, end=180, fill=color, width=w)
        d.arc([p(5, 15.5), p(19, 20.5)], start=0, end=180, fill=color, width=w)

    final_img = img.resize((size, size), Image.Resampling.LANCZOS)
    return ctk.CTkImage(light_image=final_img, dark_image=final_img, size=(size, size))
