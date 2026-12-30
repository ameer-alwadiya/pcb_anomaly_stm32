"""Is the patch that decides the score on the real defect, or did the board get caught for another reason?"""
from __future__ import annotations

import numpy as np
import pandas as pd
import tensorflow as tf

TOLERANCE = 2      # pixels between the worst patch and the marked defect that still count as a hit


def worst_patch_on_defect(x, recon, masks, patch_size: int, weights=None) -> np.ndarray:
    """One bool per image: the worst patch_size x patch_size patch touches the marked defect."""
    err = ((x - recon) ** 2).astype(np.float32)
    if weights is not None:
        err = err * weights
    err = tf.nn.avg_pool2d(err, patch_size, 1, "SAME").numpy()[..., 0]
    r = patch_size // 2 + TOLERANCE
    hits = []
    for e, m in zip(err, masks):
        i, j = np.unravel_index(e.argmax(), e.shape)
        hits.append(bool(m[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1].any()))
    return np.array(hits)


def localisation_table(scores, y, on_defect, threshold: float) -> pd.DataFrame:
    """Defects caught, and caught because of the defect itself, at the threshold and at 10% false alarms."""
    rows = []
    for name, cut in (("threshold", threshold), ("10% false alarms (test)", float(np.quantile(scores[y == 0], 0.9)))):
        caught = (scores > cut) & (y == 1)
        rows.append({"cut_off": name, "defective": int(y.sum()), "caught": int(caught.sum()),
                     "caught_on_defect": int((caught & on_defect).sum()),
                     "false_alarms": int(((scores > cut) & (y == 0)).sum())})
    return pd.DataFrame(rows)
