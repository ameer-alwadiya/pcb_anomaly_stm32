"""One folder per run: <output_dir>/<pcb_name>/<run_name>/{plots,tables,images,models,...}."""
from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..config import Config

COLAB_DRIVE_RUNS = Path("/content/drive/MyDrive/pcb_anomaly_runs")


def in_colab() -> bool:
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def resolve_output_base(cfg: Config) -> Path:
    """Explicit output_dir wins; in Colab with Drive mounted default to Drive so results survive the session."""
    if cfg.output_dir:
        return Path(cfg.output_dir)
    if in_colab() and Path("/content/drive/MyDrive").is_dir():
        return COLAB_DRIVE_RUNS
    return Path("outputs")


@dataclass
class RunDir:
    root: Path

    SUBDIRS = ("plots", "tables", "images", "models")

    @property
    def plots(self) -> Path: return self.root / "plots"
    @property
    def tables(self) -> Path: return self.root / "tables"
    @property
    def images(self) -> Path: return self.root / "images"
    @property
    def models(self) -> Path: return self.root / "models"

    def _mkdirs(self) -> "RunDir":
        for d in self.SUBDIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)
        return self

    @classmethod
    def create(cls, cfg: Config) -> "RunDir":
        base = resolve_output_base(cfg) / cfg.pcb_name
        name = cfg.run_name or f"{datetime.now():%Y%m%d-%H%M%S}_{cfg.img_size}px_lat{cfg.latent_ch}"
        run = cls(base / name)._mkdirs()
        print(f"Run folder: {run.root}")
        return run

    @classmethod
    def open(cls, cfg: Config) -> "RunDir":
        """Reuse cfg.run_name, or the most recently modified run that contains a trained model."""
        base = resolve_output_base(cfg) / cfg.pcb_name
        if cfg.run_name:
            root = base / cfg.run_name
            if not (root / "models" / "model.keras").exists():
                raise FileNotFoundError(f"No trained model in {root}. Run the 'train' stage first.")
        else:
            runs = [d for d in base.glob("*") if (d / "models" / "model.keras").exists()] if base.exists() else []
            if not runs:
                raise FileNotFoundError(f"No trained run found under {base}. Run the 'train' stage first.")
            root = max(runs, key=lambda d: (d / "models" / "model.keras").stat().st_mtime)
        run = cls(root)._mkdirs()
        print(f"Run folder: {run.root}")
        return run

    def save_config(self, cfg: Config) -> None:
        (self.root / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
