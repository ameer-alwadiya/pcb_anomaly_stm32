"""Training-time augmentation."""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from .synthetic import damage, damage_pins


def augment(x):
    x = tf.image.random_brightness(x, 0.08)
    x = tf.image.random_contrast(x, 0.9, 1.1)
    return tf.clip_by_value(x, 0.0, 1.0)


DAMAGE_WEIGHT = 10.0    # extra loss on damaged pixels; they are a tiny part of the image and would hardly count otherwise


def damaged_triple(x, share, rng, pin_share=0.0):
    """NumPy (B, H, W, 1) clean batch -> (damaged input, clean target, per-pixel loss weight)."""
    out = x.copy()
    for k in range(len(x)):
        if rng.random() < share:
            out[k, ..., 0] = damage(x[k, ..., 0], rng)
        if pin_share > 0 and rng.random() < pin_share:
            out[k, ..., 0] = damage_pins(out[k, ..., 0], rng)
    changed = np.abs(out - x)[..., 0] > 0.05
    return out, x, 1.0 + DAMAGE_WEIGHT * changed.astype(np.float32)


def aug_pair(x):
    a = augment(x)
    return a, a                     # target = what the model sees
