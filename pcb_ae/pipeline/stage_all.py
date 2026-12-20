"""Both stages in sequence."""
from __future__ import annotations

from pathlib import Path

from ..config import Config
from .stage_export import export_stage
from .stage_train import train_stage


def run_all(cfg: Config) -> Path:
    """Train, then export. Returns the run folder."""
    model, splits, run = train_stage(cfg)
    return export_stage(cfg, splits, model, run)
