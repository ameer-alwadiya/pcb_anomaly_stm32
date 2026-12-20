"""Dataset pipeline and the training loop (good images only)."""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras

from ..config import Config
from ..data import Splits
from .augmentation import aug_pair


def make_datasets(splits: Splits, cfg: Config):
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
