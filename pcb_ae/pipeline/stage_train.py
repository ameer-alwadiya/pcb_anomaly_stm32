"""Stage 1: train on good images, save the model and the float evaluation."""
from __future__ import annotations

import json

from ..config import Config
from ..data import Splits, build_splits
from ..evaluation import evaluate_float
from ..models import build_from_config
from ..training import train
from ..visualization import plots
from .common import output_dir, seed_everything


def train_stage(cfg: Config, splits: Splits | None = None):
    """Train on good images, save model.keras, config.json and the float evaluation."""
    seed_everything(cfg.seed)
    out = output_dir(cfg)
    splits = splits or build_splits(cfg)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    plots.sample_grid(splits, cfg, out, cfg.show_plots)

    model = build_from_config(cfg)
    model.summary()
    print(f"\nParameters: {model.count_params():,}  (about {model.count_params() / 1024:.0f} KB as INT8)")

    history = train(model, splits, cfg)
    plots.training_curve(history, out, cfg.show_plots)
    model.save(out / "model.keras")

    recon, scores, _ = evaluate_float(model, splits, cfg)
    plots.score_distributions(scores, splits.y_test, cfg, out, cfg.show_plots, tag="float")
    plots.reconstructions(splits, recon, out, cfg.show_plots)
    return model, splits
