"""Are all four pins present and straight? A brightness check on the aligned input image, without the model.

Each pin is looked at in four bands from top to bottom. In a band, a pin is a bright line about 2 px wide with something
darker on both sides, so its contrast is (line) - (brighter of the two sides). The line may be shifted by up to 4 px.
The board's score is the lowest of the 16 contrasts: one missing, short or bent pin is enough to make it low.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.pins import CHECK_BOTTOM, CHECK_TOP, PIN_X

BANDS = 4
SHIFTS = range(-4, 4)      # px at 192 x 192
SIDE = 4                   # px between the line and the place where its surroundings are measured
CUT_PERCENTILE = 1.0       # the cut-off is this percentile of the good training boards


def pin_contrasts(x: np.ndarray) -> np.ndarray:
    """(N, H, W, 1) aligned images in [0, 1] -> (N, bands, pins)."""
    n = x.shape[1]
    f = n / 192
    side = max(1, round(SIDE * f))
    edges = np.linspace(CHECK_TOP * n, CHECK_BOTTOM * n, BANDS + 1).round().astype(int)
    shifts = sorted({round(s * f) for s in SHIFTS})
    out = np.empty((len(x), BANDS, len(PIN_X)), np.float32)
    for b, (top, bottom) in enumerate(zip(edges[:-1], edges[1:])):
        row = x[:, top:bottom, :, 0].mean(1)
        for p, c in enumerate((PIN_X * n).round().astype(int)):
            out[:, b, p] = np.max([(row[:, c + s] + row[:, c + s + 1]) / 2
                                   - np.maximum(row[:, c + s - side], row[:, c + s + 1 + side]) for s in shifts], axis=0)
    return out


def pin_scores(x: np.ndarray) -> np.ndarray:
    """Lowest contrast per board. Low = a pin is missing, short or bent."""
    return pin_contrasts(x).min(axis=(1, 2))


def pin_cutoff(x_good: np.ndarray) -> float:
    return float(np.percentile(pin_scores(x_good), CUT_PERCENTILE))


def pin_table(model_flag, pin_flag, y) -> pd.DataFrame:
    """Defects caught and false alarms for the model alone, the pin check alone, and either of them."""
    rows = [{"check": name, "defective": int(y.sum()), "caught": int((f & (y == 1)).sum()),
             "good": int((y == 0).sum()), "false_alarms": int((f & (y == 0)).sum())}
            for name, f in (("model", model_flag), ("pin check", pin_flag), ("either", model_flag | pin_flag))]
    return pd.DataFrame(rows)
