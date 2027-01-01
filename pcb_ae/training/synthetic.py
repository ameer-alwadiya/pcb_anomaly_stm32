"""Synthetic defects: damage the input, keep the clean board as the target, so the autoencoder learns to repair.

The shapes are generic (no real defect is copied): moved patches, erased thin strips, bright blobs, scratches and
locally bent areas. Images are float32 (H, W) in [0, 1].
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..data.pins import PIN_BOTTOM, PIN_PITCH, PIN_TOP, PIN_X


def _box(rng, size, lo, hi):
    h, w = (max(2, int(rng.uniform(lo, hi) * size)) for _ in range(2))
    return int(rng.integers(0, size - h + 1)), int(rng.integers(0, size - w + 1)), h, w


def _moved_patch(x, rng):
    """Paste a patch from another place: a part that is wrong or missing."""
    n = x.shape[0]
    i, j, h, w = _box(rng, n, 0.03, 0.22)
    a, b = int(rng.integers(0, n - h + 1)), int(rng.integers(0, n - w + 1))
    out = x.copy()
    out[i:i + h, j:j + w] = x[a:a + h, b:b + w]
    return out


def _erased_strip(x, rng):
    """Replace a thin strip by what is right beside it: a missing pin, trace or edge."""
    if rng.random() < 0.25:
        return _erased_strip_v(x.T, rng).T
    return _erased_strip_v(x, rng)


def _erased_strip_v(x, rng):
    n = x.shape[0]
    h, w = int(rng.uniform(0.08, 0.28) * n), max(2, int(rng.uniform(0.02, 0.06) * n))
    i, j = int(rng.integers(0, n - h + 1)), int(rng.integers(w, n - 2 * w))
    out = x.copy()
    src = j - w if rng.random() < 0.5 else j + w
    out[i:i + h, j:j + w] = x[i:i + h, src:src + w]
    return out


def _drawn(x, rng, draw, blur):
    m = Image.new("L", x.shape[::-1], 0)
    draw(ImageDraw.Draw(m))
    a = np.asarray(m.filter(ImageFilter.GaussianBlur(blur)), np.float32) / 255.0
    level = rng.uniform(0.65, 1.0) if rng.random() < 0.8 else rng.uniform(0.0, 0.3)
    return x * (1 - a) + a * level


def _blob(x, rng):
    """A few overlapping discs: melted plastic, solder, dirt."""
    n = x.shape[0]
    cy, cx = rng.uniform(0.03, 0.97, 2) * n

    def draw(d):
        for _ in range(int(rng.integers(1, 6))):
            r = rng.uniform(0.008, 0.035) * n
            y0, x0 = cy + rng.normal(0, 0.02) * n, cx + rng.normal(0, 0.03) * n
            d.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=255)
    return _drawn(x, rng, draw, rng.uniform(0.4, 1.2))


def _scratch(x, rng):
    """One to four thin, roughly parallel lines."""
    n = x.shape[0]
    p, t = rng.uniform(0.05, 0.95, 2) * n, rng.uniform(0, np.pi)

    def draw(d):
        for _ in range(int(rng.integers(1, 5))):
            q = p + rng.normal(0, 0.02, 2) * n
            ang, half = t + rng.normal(0, 0.12), rng.uniform(0.03, 0.14) * n
            v = half * np.array([np.cos(ang), np.sin(ang)])
            d.line([tuple(q - v), tuple(q + rng.normal(0, 0.01, 2) * n), tuple(q + v)], fill=int(rng.integers(130, 256)),
                   width=int(rng.integers(1, 3)))
    return _drawn(x, rng, draw, 0.4)


def _bent(x, rng):
    """Shift the rows of a small area sideways more and more: bent pins, moved parts."""
    n = x.shape[0]
    i, j, h, w = _box(rng, n, 0.08, 0.25)
    shift = rng.uniform(0.02, 0.08) * n * rng.choice([-1, 1]) * np.linspace(0, 1, h)
    if rng.random() < 0.5:
        shift = shift[::-1]
    cols = np.clip(np.arange(w)[None] - shift[:, None], 0, w - 1).round().astype(int)
    out = x.copy()
    out[i:i + h, j:j + w] = np.take_along_axis(x[i:i + h, j:j + w], cols, axis=1)
    return out


def damage_pins(x, rng):
    """Remove, shorten or bend one or more of the four pins. Only for aligned boards."""
    n = x.shape[0]
    top, bottom, pitch = round(PIN_TOP * n), round(PIN_BOTTOM * n), PIN_PITCH * n
    out = x.copy()
    count = int(rng.choice([1, 2, 3, 4], p=[0.6, 0.25, 0.1, 0.05]))
    for p in rng.choice(len(PIN_X), count, replace=False):
        # A pin's cell also holds its shadow, which falls on the right.
        left, w = round(PIN_X[p] * n - 0.35 * pitch), round(pitch)
        kind = rng.choice(["missing", "short", "bent"], p=[0.45, 0.2, 0.35])
        start = top if kind != "short" else int(rng.uniform(top + 0.15 * (bottom - top), top + 0.7 * (bottom - top)))
        src = left - int(rng.integers(3, 6)) * w if rng.random() < 0.5 else round(PIN_X[-1] * n + rng.uniform(1.5, 4) * pitch)
        # Take the background from beside the header. The first pin's cell must not be filled from another pin.
        src = min(src, round(PIN_X[0] * n - 0.6 * pitch) - w) if src < PIN_X[-1] * n else src
        out[start:bottom, left:left + w] = x[start:bottom, src:src + w]
        if kind == "bent":
            line = x[top:bottom, left:left + max(2, round(0.6 * pitch))]
            length = int(rng.uniform(0.5, 1.0) * len(line))
            lean = rng.uniform(0.4, 2.0) * pitch * rng.choice([-1, 1])
            for r in range(length):
                j = int(np.clip(round(left + lean * r / length), 0, n - line.shape[1]))
                out[top + r, j:j + line.shape[1]] = np.maximum(out[top + r, j:j + line.shape[1]], line[r])
    return out


KINDS = (_moved_patch, _erased_strip, _blob, _scratch, _bent)


def damage(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One to three random defects."""
    out = x
    for _ in range(int(rng.integers(1, 4))):
        out = KINDS[int(rng.integers(len(KINDS)))](out, rng)
    return np.clip(out, 0.0, 1.0).astype(np.float32)
