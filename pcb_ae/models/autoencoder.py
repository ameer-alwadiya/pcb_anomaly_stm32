"""Convolutional autoencoder built only from ops that TFLite Micro / CMSIS-NN support."""
from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

from ..config import Config


def build_autoencoder(img_size: int, latent_ch: int) -> keras.Model:
    inp = keras.Input((img_size, img_size, 1), name="image")
    x = inp
    for c in (16, 32, 64, 64):                                   # encoder: /2 each step -> img/16
        x = layers.Conv2D(c, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2D(latent_ch, 1, padding="same")(x)           # bottleneck (linear)
    size = img_size // 16

    for c in (64, 32, 16, 8):                                    # decoder: conv first, then upsample
        x = layers.Conv2D(c, 3, padding="same", activation="relu")(x)
        size *= 2
        # static-shape nearest resize -> single RESIZE_NEAREST_NEIGHBOR op
        # (UpSampling2D in Keras 3 exports as a tile/reshape chain)
        x = layers.Resizing(size, size, interpolation="nearest")(x)
    out = layers.Conv2D(1, 3, padding="same", activation="sigmoid", name="recon")(x)
    return keras.Model(inp, out, name="pcb_ae")


def build_from_config(cfg: Config) -> keras.Model:
    return build_autoencoder(cfg.img_size, cfg.latent_ch)
