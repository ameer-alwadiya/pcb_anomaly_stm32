"""Find the board in a colour photo and warp it to one fixed position, size and orientation (pins down).

Works for blue boards on a neutral background (pcb1). It uses only integer-friendly operations (a colour difference,
first/last hits per row and column, a vote over line slopes), so the same steps can run on the MCU.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

DETECT_W = 351            # detection runs on a small copy, 1/4 of the VisA image width
BLUE_MIN = 40             # blue minus red above this = solder mask
# Crop around the board, as fractions of the board WIDTH. Pins need more room below, including bent ones.
MARGIN_SIDE, MARGIN_TOP, MARGIN_BOTTOM = 0.03, 0.03, 0.20
SLOPES = np.arange(-0.10, 0.1001, 0.004)
ASPECT_RANGE = (0.38, 0.50)   # plausible board height / width


@dataclass
class Pose:
    cx: float             # board centre, width and height in pixels of the original image
    cy: float
    width: float
    height: float
    angle: float          # radians, slope of the long edges
    pins_up: bool


def _long_edges(pos: np.ndarray, top: np.ndarray, bot: np.ndarray):
    """Lines hit = a * pos + b for the top and bottom edge.

    Both edges share one slope, so every candidate slope is tried and the one whose two lines collect the most hits
    wins. Rings and crystals that cover part of an edge collect fewer hits. The winner is refined by least squares.
    """
    best = (-1, 0.0, 0.0, 0.0)
    for a in SLOPES:
        votes, lines = 0, []
        for hit in (top, bot):
            count = np.bincount(np.round(hit - a * pos).astype(int) + 100)
            pair = count[:-1] + count[1:]                      # two neighbouring bins, tolerant to rounding
            k = int(pair.argmax())
            votes += int(pair[k])
            lines.append(k + 0.5 - 100)
        if votes > best[0]:
            best = (votes, a, *lines)
    out = []
    for hit, b in ((top, best[2]), (bot, best[3])):
        keep = np.abs(hit - (best[1] * pos + b)) <= 1.5
        out.append(np.polyfit(pos[keep], hit[keep], 1) if keep.sum() >= 20 else (best[1], b))
    return out


def find_board(rgb: Image.Image) -> Pose | None:
    """Pose of the board, or None if no plausible board is found."""
    f = rgb.width / DETECT_W
    small = np.asarray(rgb.resize((DETECT_W, round(rgb.height / f)), Image.BOX), dtype=np.int16)
    blue = (small[..., 2] - small[..., 0]) > BLUE_MIN
    rows = np.where(blue.sum(1) > 0.15 * DETECT_W)[0]
    if len(rows) < 20:
        return None
    blue[:max(rows[0] - 6, 0)] = blue[rows[-1] + 7:] = False       # ignore stray blue far from the board
    cols = np.where(blue.sum(0) > 0.2 * len(rows))[0]
    if len(cols) < 100:
        return None

    c = np.arange(cols[0] + 4, cols[-1] - 3)
    c = c[blue[:, c].any(0)]
    top, bot = blue[:, c].argmax(0), blue.shape[0] - blue[::-1, c].argmax(0)
    (a1, b1), (a2, b2) = _long_edges(c, top, bot)
    r = np.arange(rows[0] + 4, rows[-1] - 3)
    r = r[blue[r].any(1)]
    left = float(np.median(blue[r].argmax(1)))
    right = float(np.median(blue.shape[1] - blue[r, ::-1].argmax(1)))

    slope = (a1 + a2) / 2
    cx = (left + right) / 2
    y1, y2 = a1 * cx + b1, a2 * cx + b2
    width, height = right - left, y2 - y1
    if not (0.4 * DETECT_W < width < DETECT_W and ASPECT_RANGE[0] < height / width < ASPECT_RANGE[1]):
        return None

    # The silver crystal sits opposite the pins: the edge strip that is less blue is the crystal side.
    x0, x1, h = int(cx - 0.08 * width), int(cx + 0.08 * width), height
    up = blue[int(y1 + 0.05 * h):int(y1 + 0.20 * h), x0:x1].mean()
    down = blue[int(y2 - 0.20 * h):int(y2 - 0.05 * h), x0:x1].mean()
    return Pose(cx * f, (y1 + y2) / 2 * f, width * f, height * f, float(np.arctan(slope)), bool(up > down))


def align(rgb: Image.Image, pose: Pose, size: int) -> Image.Image:
    """Grayscale size x size crop with the board upright, pins down. The crop is stretched to fill the square."""
    w, h = pose.width, pose.height
    x0, x1 = -w * (0.5 + MARGIN_SIDE), w * (0.5 + MARGIN_SIDE)
    y0, y1 = -h / 2 - w * MARGIN_TOP, h / 2 + w * MARGIN_BOTTOM
    big = size * 4                                   # warp near full resolution, then average down (no aliasing)
    sx, sy = (x1 - x0) / big, (y1 - y0) / big
    t = pose.angle + (np.pi if pose.pins_up else 0.0)
    cos, sin = np.cos(t), np.sin(t)
    m = (cos * sx, -sin * sy, pose.cx + cos * x0 - sin * y0,
         sin * sx, cos * sy, pose.cy + sin * x0 + cos * y0)
    return rgb.convert("L").transform((big, big), Image.AFFINE, m, Image.BILINEAR).resize((size, size), Image.BOX)
