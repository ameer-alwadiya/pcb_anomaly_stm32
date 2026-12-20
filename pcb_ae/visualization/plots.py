"""All figures. Each one is saved as PNG in the output folder and optionally shown."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from ..data import Splits


def _finish(fig, out_dir: Path, name: str, show: bool) -> None:
    fig.savefig(Path(out_dir) / f"{name}.png", dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def sample_grid(splits: Splits, cfg, out_dir, show=False) -> None:
    X_ta = splits.X_test[splits.y_test == 1]
    fig, ax = plt.subplots(2, 6, figsize=(14, 5))
    for i in range(6):
        ax[0, i].imshow(splits.X_train[i, ..., 0], cmap="gray", vmin=0, vmax=1); ax[0, i].axis("off")
        ax[1, i].imshow(X_ta[i, ..., 0], cmap="gray", vmin=0, vmax=1); ax[1, i].axis("off")
    ax[0, 0].set_title("good (train)", loc="left"); ax[1, 0].set_title("defective (test)", loc="left")
    fig.suptitle(f"{cfg.pcb_name} at {cfg.img_size}x{cfg.img_size} grayscale. "
                 "If defects are invisible here, raise img_size")
    fig.tight_layout()
    _finish(fig, out_dir, "samples", show)


def training_curve(history, out_dir, show=False) -> None:
    fig = plt.figure()
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.title("Training curve")
    _finish(fig, out_dir, "training_curve", show)


def score_distributions(scores, y, cfg, out_dir, show=False, tag="float") -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].hist(scores[y == 0], bins=30, alpha=.7, label="good")
    ax[0].hist(scores[y == 1], bins=30, alpha=.7, label="defective")
    ax[0].set_xlabel(f"anomaly score ({cfg.score_method})"); ax[0].legend()
    ax[0].set_title(f"Score distributions ({tag})")
    fpr, tpr, _ = roc_curve(y, scores)
    ax[1].plot(fpr, tpr); ax[1].plot([0, 1], [0, 1], "--", c="gray")
    ax[1].set_xlabel("false positive rate"); ax[1].set_ylabel("true positive rate")
    ax[1].set_title(f"ROC ({tag})")
    fig.tight_layout()
    _finish(fig, out_dir, f"scores_{tag}", show)


def reconstructions(splits: Splits, recon, out_dir, show=False) -> None:
    y = splits.y_test
    sel = list(np.where(y == 0)[0][:3]) + list(np.where(y == 1)[0][:3])
    fig, ax = plt.subplots(3, len(sel), figsize=(2.4 * len(sel), 7))
    for j, i in enumerate(sel):
        ax[0, j].imshow(splits.X_test[i, ..., 0], cmap="gray", vmin=0, vmax=1)
        ax[1, j].imshow(recon[i, ..., 0], cmap="gray", vmin=0, vmax=1)
        ax[2, j].imshow((splits.X_test[i, ..., 0] - recon[i, ..., 0]) ** 2, cmap="inferno")
        ax[0, j].set_title("good" if y[i] == 0 else "defective", fontsize=9)
        for r in range(3):
            ax[r, j].axis("off")
    ax[0, 0].text(-0.1, 0.5, "input", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right")
    fig.tight_layout()
    _finish(fig, out_dir, "reconstructions", show)


def int8_histogram(scores_q, y, threshold, cfg, out_dir, show=False) -> None:
    fig = plt.figure()
    plt.hist(scores_q[y == 0], bins=30, alpha=.7, label="good")
    plt.hist(scores_q[y == 1], bins=30, alpha=.7, label="defective")
    plt.axvline(threshold, c="k", ls="--", label="threshold"); plt.legend()
    plt.xlabel(f"anomaly score ({cfg.score_method}, INT8 pipeline)"); plt.title("INT8 score distributions")
    _finish(fig, out_dir, "scores_int8", show)
