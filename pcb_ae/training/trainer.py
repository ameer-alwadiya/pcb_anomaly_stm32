"""Dataset pipeline and the training loop (good images only)."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras

from ..config import Config
from ..data import Splits
from .augmentation import aug_pair, augment, damaged_triple


def make_repair_datasets(splits: Splits, cfg: Config):
    """Damaged input, clean target. Validation damage is fixed, so val_loss is comparable between epochs."""
    rng = np.random.default_rng(cfg.seed)

    def hurt(x):
        shape = x.shape
        a, b, w = tf.numpy_function(lambda v: damaged_triple(v, cfg.synthetic_defects, rng, cfg.pin_defects), [x], [tf.float32] * 3)
        a.set_shape(shape); b.set_shape(shape); w.set_shape(shape[:3])
        return a, b, w

    # The damage step runs in one thread because the random generator is shared.
    train_ds = (tf.data.Dataset.from_tensor_slices(splits.X_train)
                .shuffle(len(splits.X_train), seed=cfg.seed)
                .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(cfg.batch_size).map(hurt).prefetch(tf.data.AUTOTUNE))
    val = damaged_triple(splits.X_val, cfg.synthetic_defects, np.random.default_rng(cfg.seed + 1), cfg.pin_defects)
    return train_ds, tf.data.Dataset.from_tensor_slices(val).batch(cfg.batch_size)


def make_datasets(splits: Splits, cfg: Config):
    if cfg.synthetic_defects > 0 or cfg.pin_defects > 0:
        return make_repair_datasets(splits, cfg)
    train_ds = (tf.data.Dataset.from_tensor_slices(splits.X_train)
                .shuffle(len(splits.X_train), seed=cfg.seed)
                .map(aug_pair, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE))
    val_ds = tf.data.Dataset.from_tensor_slices((splits.X_val, splits.X_val)).batch(cfg.batch_size)
    return train_ds, val_ds


def train(model: keras.Model, splits: Splits, cfg: Config) -> keras.callbacks.History:
    train_ds, val_ds = make_datasets(splits, cfg)
    model.compile(optimizer=keras.optimizers.Adam(cfg.learning_rate), loss="mse", jit_compile=False)
    return model.fit(
        train_ds, validation_data=val_ds, epochs=cfg.epochs, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5)])
