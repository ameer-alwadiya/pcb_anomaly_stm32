"""Threshold selection and confusion counts."""
from __future__ import annotations

import numpy as np


def choose_threshold(val_scores: np.ndarray, percentile: float) -> float:
    """Threshold from validation GOOD images only (never from test data)."""
    return float(np.percentile(val_scores, percentile))


def confusion(scores: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    pred = (scores > threshold).astype(int)
    return {"tp": int(((pred == 1) & (y == 1)).sum()), "fn": int(((pred == 0) & (y == 1)).sum()),
            "fp": int(((pred == 1) & (y == 0)).sum()), "tn": int(((pred == 0) & (y == 0)).sum())}
