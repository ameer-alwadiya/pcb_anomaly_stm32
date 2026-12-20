"""TFLite conversion: float baseline and full INT8."""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from ..config import Config
from ..data import Splits


def convert_float(model) -> bytes:
    return tf.lite.TFLiteConverter.from_keras_model(model).convert()


def convert_int8(model, splits: Splits, cfg: Config) -> bytes:
    """Weights AND activations INT8, INT8 input/output (what a camera frame buffer feeds in)."""
    n = min(cfg.n_calib, len(splits.X_train))
    calib = splits.X_train[np.random.default_rng(cfg.seed).choice(len(splits.X_train), n, replace=False)]

    def representative_data():
        for x in calib:
            yield [x[None].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_data
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()
