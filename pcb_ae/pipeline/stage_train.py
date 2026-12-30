"""Stage 1: train on good images; save the model, training history and the float evaluation."""
from __future__ import annotations

import time

from ..config import Config
from ..data import Splits, build_splits
from ..evaluation import evaluate_float
from ..models import build_from_config
from ..reporting import RunDir, tables
from ..scoring import fit_error_weights
from ..training import train
from ..visualization import plots
from .common import seed_everything


def train_stage(cfg: Config, splits: Splits | None = None, run: RunDir | None = None):
    """Returns (model, splits, run). Results go to a new run folder unless `run` is given."""
    seed_everything(cfg.seed)
    splits = splits or build_splits(cfg)
    run = run or RunDir.create(cfg)
    run.save_config(cfg)

    plots.sample_grid(splits, cfg, run.plots, cfg.show_plots)

    model = build_from_config(cfg)
    model.summary()
    stats = tables.write_model_tables(model, run)
    print(f"\nParameters: {stats['params']:,}  (about {stats['params'] / 1024:.0f} KB as INT8) | "
          f"{stats['macs'] / 1e6:.1f} M MACs per inference")

    t0 = time.perf_counter()
    history = train(model, splits, cfg)
    info = tables.write_history(history, cfg, run, time.perf_counter() - t0)
    print(f"Trained {info['epochs_run']} epochs, best epoch {info['best_epoch']}, {info['train_seconds'] / 60:.1f} min")
    plots.training_curve(history, run.plots, cfg.show_plots)
    model.save(run.models / "model.keras")

    weights = None
    if cfg.normalise_errors:
        recon_train = model.predict(splits.X_train, batch_size=64, verbose=0)
        weights = fit_error_weights(splits.X_train, recon_train, cfg.patch_size, cfg.norm_floor).values
    recon, scores, _ = evaluate_float(model, splits, cfg, weights)
    plots.score_distributions(scores, splits.y_test, cfg, run.plots, cfg.show_plots, tag="float")
    plots.reconstructions(splits, recon, run.plots, cfg.show_plots, weights)
    return model, splits, run
