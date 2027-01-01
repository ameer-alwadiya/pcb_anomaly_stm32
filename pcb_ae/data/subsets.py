"""Fixed split of the test boards into a development half and a final half."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def defect_types(root: Path, pcb: str, names: list[str], y: np.ndarray) -> list[str]:
    """Defect label of every test image; "defective" if VisA's image_anno.csv is not available."""
    csv = Path(root) / pcb / "image_anno.csv"
    known = {}
    if csv.exists():
        df = pd.read_csv(csv)
        df = df[df["label"] != "normal"]
        known = {Path(i).name: str(l) for i, l in zip(df["image"], df["label"])}
    return [known.get(n, "defective") if bad else "good" for n, bad in zip(names, y)]


def dev_mask(names: list[str], types: list[str], pins_up: np.ndarray) -> np.ndarray:
    """True for boards in the dev half. Defect types and orientations are divided evenly.

    The split never depends on cfg.seed, so every run is compared on the same boards.
    """
    rng = np.random.default_rng(0)
    simple = ["combinations" if "," in t else t for t in types]
    tie = rng.permutation(len(names))
    # Within a label, boards are ordered by orientation, type, then at random; every second one goes to dev.
    order = sorted(range(len(names)), key=lambda i: (types[i] != "good", int(pins_up[i]), simple[i], tie[i]))
    dev = np.zeros(len(names), dtype=bool)
    dev[order[::2]] = True
    return dev
