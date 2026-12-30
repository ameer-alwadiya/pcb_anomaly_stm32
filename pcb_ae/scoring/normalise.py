"""Error-map normalisation: down-weight pixels the autoencoder always reconstructs badly (edges, text, pins)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf


@dataclass
class ErrorWeights:
    """Per-pixel weights stored as uint8 + scale, exactly as they are kept in the MCU's flash."""
    q: np.ndarray      # (H, W, 1) uint8
    scale: float

    @property
    def values(self) -> np.ndarray:
        return self.q.astype(np.float32) * np.float32(self.scale)


def fit_error_weights(x: np.ndarray, recon: np.ndarray, patch_size: int = 5, floor: float = 0.5) -> ErrorWeights:
    """Fit weights on GOOD images: weight = m / (typical_error + floor * m), m = mean of typical_error.

    typical_error is the per-pixel mean squared error, box-smoothed because boards shift by a few pixels.
    `floor` caps every weight at 1 / floor, so noise in the quiet background is not blown up.
    """
    typical = np.mean((x - recon) ** 2, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    typical = tf.nn.avg_pool2d(typical, ksize=patch_size, strides=1, padding="SAME").numpy()[0]
    m = max(float(typical.mean()), 1e-12)
    w = m / (typical + floor * m)
    scale = float(w.max()) / 255.0
    return ErrorWeights(np.clip(np.round(w / scale), 1, 255).astype(np.uint8), scale)
