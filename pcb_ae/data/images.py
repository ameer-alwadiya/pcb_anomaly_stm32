"""Image decoding to normalised grayscale arrays."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image


def load_gray(path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        im.draft("L", (size * 4, size * 4))          # fast JPEG decode at reduced size
        im = im.convert("L").resize((size, size), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def load_many(paths, size: int) -> np.ndarray:
    with ThreadPoolExecutor(8) as ex:
        arr = list(ex.map(lambda p: load_gray(p, size), paths))
    return np.stack(arr)[..., None].astype(np.float32) / 255.0
