"""Helpers shared by all stages."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from ..config import Config


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


def output_dir(cfg: Config) -> Path:
    d = Path(cfg.output_dir) / cfg.pcb_name
    d.mkdir(parents=True, exist_ok=True)
    return d
