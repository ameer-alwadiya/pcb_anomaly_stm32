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
    for row, X in zip(ax, (splits.X_train, X_ta)):
        for a in row:
            a.axis("off")
        for a, x in zip(row, X):                     # small datasets may have fewer than six
            a.imshow(x[..., 0], cmap="gray", vmin=0, vmax=1)
    ax[0, 0].set_title("good (train)", loc="left"); ax[1, 0].set_title("defective (test)", loc="left")
    fig.suptitle(f"{cfg.pcb_name} at {cfg.img_size}x{cfg.img_size} grayscale. "
                 "If defects are invisible here, raise img_size")
    fig.tight_layout()
    _finish(fig, out_dir, "samples", show)


def training_curve(history, out_dir, show=False) -> None:
    h = history.history
    lr = h.get("learning_rate", h.get("lr"))
    fig, ax = plt.subplots(1, 2 if lr else 1, figsize=(11 if lr else 6, 3.8))
    ax = np.atleast_1d(ax)
    ax[0].plot(h["loss"], label="train"); ax[0].plot(h["val_loss"], label="val")
    best = int(np.argmin(h["val_loss"]))
    ax[0].axvline(best, c="gray", ls=":", label=f"best epoch {best + 1}")
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("MSE"); ax[0].legend()
    ax[0].set_title("Training curve")
    if lr:
        ax[1].plot(lr); ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].set_title("Learning rate")
    fig.tight_layout()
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


def error_weights(weights, out_dir, show=False) -> None:
    fig = plt.figure()
    plt.imshow(weights[..., 0], cmap="viridis"); plt.colorbar(label="weight"); plt.axis("off")
    plt.title("Error weights (dark = usually badly reconstructed)")
    _finish(fig, out_dir, "error_weights", show)


def reconstructions(splits: Splits, recon, out_dir, show=False, weights=None) -> None:
    err = (splits.X_test - recon) ** 2
    if weights is not None:
        err = err * weights
    y = splits.y_test
    sel = list(np.where(y == 0)[0][:3]) + list(np.where(y == 1)[0][:3])
    fig, ax = plt.subplots(3, len(sel), figsize=(2.4 * len(sel), 7))
    for j, i in enumerate(sel):
        ax[0, j].imshow(splits.X_test[i, ..., 0], cmap="gray", vmin=0, vmax=1)
        ax[1, j].imshow(recon[i, ..., 0], cmap="gray", vmin=0, vmax=1)
        ax[2, j].imshow(err[i, ..., 0], cmap="inferno")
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


def roc_compare(y, scores_f, scores_q, out_dir, show=False) -> None:
    from sklearn.metrics import roc_auc_score
    fig = plt.figure(figsize=(4.8, 4.2))
    for name, sc in (("float", scores_f), ("INT8", scores_q)):
        fpr, tpr, _ = roc_curve(y, sc)
        plt.plot(fpr, tpr, label=f"{name} (AUROC {roc_auc_score(y, sc):.3f})")
    plt.plot([0, 1], [0, 1], "--", c="gray")
    plt.xlabel("false positive rate"); plt.ylabel("true positive rate"); plt.legend(); plt.title("ROC: float vs INT8")
    _finish(fig, out_dir, "roc_float_vs_int8", show)


def confusion_matrix(op: dict, threshold: float, out_dir, show=False) -> None:
    m = np.array([[op["tn"], op["fp"]], [op["fn"], op["tp"]]])
    fig, a = plt.subplots(figsize=(4, 3.6))
    a.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        a.text(j, i, int(v), ha="center", va="center", fontsize=14, color="white" if v > m.max() / 2 else "black")
    a.set_xticks([0, 1], ["pred good", "pred defective"]); a.set_yticks([0, 1], ["good", "defective"])
    a.set_title(f"Confusion matrix (threshold {threshold:.4g})")
    fig.tight_layout()
    _finish(fig, out_dir, "confusion_matrix", show)


def threshold_sweep_plot(sweep, out_dir, show=False) -> None:
    fig = plt.figure(figsize=(6, 3.8))
    plt.plot(sweep["val_percentile"], sweep["recall"], "o-", label="defects caught (recall)")
    plt.plot(sweep["val_percentile"], sweep["false_positive_rate"], "s-", label="good flagged (FPR)")
    plt.xlabel("threshold = percentile of validation-good scores"); plt.ylim(-0.02, 1.02)
    plt.legend(); plt.title("Threshold trade-off (evaluated on test)")
    _finish(fig, out_dir, "threshold_sweep", show)


def float_vs_int8_scatter(y, scores_f, scores_q, out_dir, show=False) -> None:
    fig = plt.figure(figsize=(4.6, 4.2))
    for lab, name in ((0, "good"), (1, "defective")):
        plt.scatter(scores_f[y == lab], scores_q[y == lab], s=12, alpha=.7, label=name)
    lim = [0, max(scores_f.max(), scores_q.max()) * 1.05]
    plt.plot(lim, lim, "--", c="gray")
    plt.xlabel("score (float)"); plt.ylabel("score (INT8)"); plt.legend(); plt.title("Quantisation effect on scores")
    _finish(fig, out_dir, "float_vs_int8_scores", show)


def method_auroc_bars(aucs_f, aucs_q, out_dir, show=False) -> None:
    names = list(aucs_f); x = np.arange(len(names))
    fig = plt.figure(figsize=(5.2, 3.6))
    plt.bar(x - 0.2, [aucs_f[m] for m in names], 0.4, label="float")
    plt.bar(x + 0.2, [aucs_q[m] for m in names], 0.4, label="INT8")
    plt.xticks(x, names); plt.ylim(0.4, 1.0); plt.ylabel("AUROC"); plt.legend(); plt.title("AUROC by score method")
    _finish(fig, out_dir, "auroc_by_method", show)


def layer_cost(layer_df, out_dir, show=False) -> None:
    d = layer_df[layer_df["params"] > 0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(d["layer"], d["params"] / 1000); ax[0].set_ylabel("parameters (k)"); ax[0].set_title("Parameters per layer")
    ax[1].bar(d["layer"], d["macs"] / 1e6, color="tab:orange"); ax[1].set_ylabel("MACs (millions)")
    ax[1].set_title("Compute per layer")
    for a in ax:
        a.tick_params(axis="x", rotation=70)
    fig.tight_layout()
    _finish(fig, out_dir, "layer_cost", show)
