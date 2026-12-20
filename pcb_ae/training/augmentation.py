"""Training-time augmentation."""
from __future__ import annotations

import tensorflow as tf


def augment(x):
    x = tf.image.random_brightness(x, 0.08)
    x = tf.image.random_contrast(x, 0.9, 1.1)
    return tf.clip_by_value(x, 0.0, 1.0)


def aug_pair(x):
    a = augment(x)
    return a, a                     # target = what the model sees
