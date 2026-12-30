"""Anomaly scores from per-pixel squared reconstruction error."""
from __future__ import annotations

from functools import partial
from typing import Callable

import numpy as np
import tensorflow as tf

from ..config import Config


def anomaly_scores(x: np.ndarray, recon: np.ndarray, method: str = "patchmax",
                   patch_size: int = 5, topk_fraction: float = 0.01,
                   weights: np.ndarray | None = None) -> np.ndarray:
    """Return one score per image. Higher = more anomalous.

    mean     : average over all pixels (cheapest, but small defects get diluted)
    patchmax : worst patch_size x patch_size average (smooths single-pixel noise)
    topk     : mean of the worst `topk_fraction` pixels
    weights  : optional (H, W, 1) map multiplied into the squared error first (see normalise.py)
    """
    err = ((x - recon) ** 2).astype(np.float32)               # (N, H, W, 1)
    if weights is not None:
        err = err * weights
    n = len(x)
    if method == "mean":
        return err.reshape(n, -1).mean(1)
    if method == "patchmax":
        smooth = tf.nn.avg_pool2d(err, ksize=patch_size, strides=1, padding="SAME").numpy()
        return smooth.reshape(n, -1).max(1)
    if method == "topk":
        flat = err.reshape(n, -1)
        k = max(1, int(round(flat.shape[1] * topk_fraction)))
        return np.partition(flat, flat.shape[1] - k, axis=1)[:, -k:].mean(1)
    raise ValueError(f"unknown score method: {method}")


def make_scorer(cfg: Config, weights: np.ndarray | None = None) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Scorer bound to the configured method, so call sites stay one-liners."""
    return partial(anomaly_scores, method=cfg.score_method,
                   patch_size=cfg.patch_size, topk_fraction=cfg.topk_fraction, weights=weights)
