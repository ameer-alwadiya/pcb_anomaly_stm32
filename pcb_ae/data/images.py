"""Image decoding to normalised grayscale arrays."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from .align import align, find_board


def load_gray(path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        im.draft("L", (size * 4, size * 4))          # fast JPEG decode at reduced size
        im = im.convert("L").resize((size, size), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def load_many(paths, size: int) -> np.ndarray:
    with ThreadPoolExecutor(8) as ex:
        arr = list(ex.map(lambda p: load_gray(p, size), paths))
    return np.stack(arr)[..., None].astype(np.float32) / 255.0


def load_boards(paths, size: int, align_boards: bool):
    """Return (images, orientation), orientation being 1 = pins up, 0 = pins down, -1 = board not found.

    With align_boards, a board that is not found falls back to the whole image, so it scores as unusual.
    """
    def one(p):
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        pose = find_board(rgb)
        img = np.asarray(align(rgb, pose, size), dtype=np.uint8) if align_boards and pose else load_gray(p, size)
        return img, -1 if pose is None else int(pose.pins_up)

    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(one, paths))
    pins_up = np.array([o for _, o in out], dtype=int)
    missed = int((pins_up < 0).sum())
    if align_boards and missed:
        if missed > 0.05 * len(out):
            raise RuntimeError(f"Board not found in {missed} of {len(out)} images. align_boards only supports blue "
                               "boards on a neutral background (pcb1). Use --no-align-boards.")
        print(f"Warning: board not found in {missed} of {len(out)} images; the whole image is used for those")
    return np.stack([i for i, _ in out])[..., None].astype(np.float32) / 255.0, pins_up
