"""Train / validation / test split of the chosen PCB."""
from __future__ import annotations

from dataclasses import dataclass, field

from pathlib import Path

import numpy as np

from ..config import Config
from .archive import locate_dataset
from .images import load_boards, load_many, load_masks
from .samples import list_samples
from .subsets import defect_types, dev_mask


@dataclass
class Splits:
    X_train: np.ndarray   # (N, H, W, 1) float32 in [0, 1], good images only
    X_val: np.ndarray     # held-out good images (threshold + early stopping)
    X_test: np.ndarray    # good + defective test images
    y_test: np.ndarray    # 0 = good, 1 = defective
    test_names: list = field(default_factory=list)   # file name of every test image
    pins_up_test: np.ndarray | None = None           # 1 = pins up, 0 = pins down, -1 = unknown (as photographed)
    masks_test: np.ndarray | None = None             # (N, H, W) bool, the marked defect; empty for good boards
    types_test: list = field(default_factory=list)   # "good" or the defect label


def build_splits(cfg: Config) -> Splits:
    root, csv = locate_dataset(cfg)
    print("Dataset root:", root)
    print("Split file  :", csv if csv else "not found (using fallback split)")

    tr_n, te_n, te_a = list_samples(cfg, root, csv)
    print(f"train normal: {len(tr_n)} | test normal: {len(te_n)} | test anomaly: {len(te_a)}")
    if not tr_n or not te_a:
        raise RuntimeError("No images found - check pcb_name and the archive")

    X_all = load_boards(tr_n, cfg.img_size, True)[0] if cfg.align_boards else load_many(tr_n, cfg.img_size)
    X_tn, up_n = load_boards(te_n, cfg.img_size, cfg.align_boards)
    X_ta, up_a = load_boards(te_a, cfg.img_size, cfg.align_boards)

    rng = np.random.default_rng(cfg.seed)
    idx = rng.permutation(len(X_all))
    n_val = int(len(idx) * cfg.val_fraction)
    X_val, X_train = X_all[idx[:n_val]], X_all[idx[n_val:]]

    X_test = np.concatenate([X_tn, X_ta])
    y_test = np.concatenate([np.zeros(len(X_tn)), np.ones(len(X_ta))]).astype(int)
    print("train", X_train.shape, "| val", X_val.shape, "| test", X_test.shape,
          "| defective in test:", int(y_test.sum()))
    test_names = [Path(p).name for p in list(te_n) + list(te_a)]
    pins_up = np.concatenate([up_n, up_a])
    types = defect_types(root, cfg.pcb_name, test_names, y_test)
    m = load_masks([Path(p) for p in te_a], cfg.img_size, cfg.align_boards)
    masks = None if m is None else np.concatenate([np.zeros((len(te_n), *m.shape[1:]), dtype=bool), m])

    if cfg.test_subset != "all":
        keep = dev_mask(test_names, types, pins_up)
        if cfg.test_subset == "final":
            keep = ~keep
        X_test, y_test, pins_up = X_test[keep], y_test[keep], pins_up[keep]
        test_names = [n for n, k in zip(test_names, keep) if k]
        types = [t for t, k in zip(types, keep) if k]
        masks = None if masks is None else masks[keep]
        print(f"test subset '{cfg.test_subset}': {len(y_test)} boards, {int(y_test.sum())} defective")
    return Splits(X_train, X_val, X_test, y_test, test_names, pins_up, masks, types)
