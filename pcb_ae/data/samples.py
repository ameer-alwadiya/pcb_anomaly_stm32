"""List train/test image paths from the VisA split CSV (or a folder fallback)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import Config


def list_samples(cfg: Config, root: Path, csv: Path | None):
    """Return (train_normal, test_normal, test_anomaly) as lists of image paths."""
    if csv is not None:
        df = pd.read_csv(csv)
        df = df[df["object"] == cfg.pcb_name].copy()
        df["label"] = df["label"].str.lower()
        df["split"] = df["split"].str.lower()

        def pick(split, label):
            return [root / p for p in df[(df["split"] == split) & (df["label"] == label)]["image"]]

        return pick("train", "normal"), pick("test", "normal"), pick("test", "anomaly")

    # fallback: folder layout <pcb>/Data/Images/{Normal,Anomaly}
    normal = sorted((root / cfg.pcb_name / "Data/Images/Normal").glob("*"))
    anomaly = sorted((root / cfg.pcb_name / "Data/Images/Anomaly").glob("*"))
    return normal[:-100], normal[-100:], anomaly
