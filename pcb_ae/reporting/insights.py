"""Rule-based insights computed from a finished run. Plain heuristics, not guarantees: they point at what to look at."""
from __future__ import annotations

from dataclasses import dataclass

LEVELS = ("good", "info", "warn", "bad")


@dataclass
class Insight:
    level: str
    title: str
    text: str


def generate(r: dict) -> list[Insight]:
    out: list[Insight] = []
    add = lambda level, title, text: out.append(Insight(level, title, text))
    method = r["method"]
    auc_q, auc_f = r["auc_q"][method], r["auc_f"][method]

    # ---- detection quality
    if auc_q >= 0.95:
        add("good", "Detection quality", f"INT8 AUROC is {auc_q:.3f} ({method} score): defective images are almost always scored above good ones.")
    elif auc_q >= 0.85:
        add("info", "Detection quality", f"INT8 AUROC is {auc_q:.3f} ({method} score): usable, but expect a visible overlap between good and defective scores.")
    elif auc_q >= 0.70:
        add("warn", "Detection quality", f"INT8 AUROC is {auc_q:.3f}: moderate. The model reconstructs many defects well, which usually means the bottleneck is too wide or the defects are small relative to the input size. Try a smaller latent_ch, a higher img_size, or denoising training.")
    else:
        add("bad", "Detection quality", f"INT8 AUROC is {auc_q:.3f}, close to chance. Check the sample and reconstruction plots: if defects are invisible at {r['img_size']}x{r['img_size']}, raise img_size; if the reconstruction copies defects, shrink latent_ch.")

    # ---- orientation
    for g in r.get("orientation") or []:
        few = min(g["good"], g["defective"]) < 20
        auc = "not defined" if g["auroc_int8"] != g["auroc_int8"] else f"{g['auroc_int8']:.3f}"
        add("info", f"Boards {g['orientation']}", f"INT8 AUROC {auc} on {g['good']} good and {g['defective']} defective boards; {g['defects_caught']} defects caught, {g['false_alarms']} false alarms." + (" Too few boards for a reliable figure." if few else " Orientation cannot inflate this figure, so prefer it to the overall AUROC."))

    # ---- right reason
    for g in r.get("localisation") or []:
        add("info", f"Right reason, {g['cut_off']}", f"{g['caught']} of {g['defective']} defects caught, {g['caught_on_defect']} of them with the worst patch on the marked defect. The rest were caught for another reason, so they may be luck.")

    # ---- quantisation
    drop = auc_f - auc_q
    if drop > 0.02:
        add("warn", "Quantisation", f"INT8 loses {drop:.3f} AUROC against float. Try more calibration images (n_calib), or quantisation-aware training.")
    elif drop < -0.01:
        add("info", "Quantisation", f"INT8 AUROC is {-drop:.3f} higher than float. That is within noise for a test set of this size, not a real gain.")
    else:
        add("good", "Quantisation", f"INT8 is within {abs(drop):.3f} AUROC of float; model size {r['float_kb']:.0f} KB -> {r['int8_kb']:.0f} KB.")

    # ---- score method
    best_m = max(r["auc_q"], key=r["auc_q"].get)
    if best_m != method and r["auc_q"][best_m] - auc_q > 0.02:
        add("info", "Score method", f"'{best_m}' reaches INT8 AUROC {r['auc_q'][best_m]:.3f} vs {auc_q:.3f} for the configured '{method}'. Re-run the export stage with --score-method {best_m} to compare (no retraining needed; the firmware must use the same method).")
    else:
        add("info", "Score method", f"The configured '{method}' score is within 0.02 AUROC of the best method ('{best_m}').")

    # ---- error normalisation
    if r.get("auc_raw") is not None:
        gain = auc_q - r["auc_raw"]
        add("warn" if gain < -0.01 else "info", "Error normalisation", f"INT8 AUROC is {auc_q:.3f} with normalised errors vs {r['auc_raw']:.3f} without ({gain:+.3f}). Changes of a few hundredths are within noise for a test set of this size. Disable with --no-normalise-errors.")

    # ---- separation
    if r["median_good"] > 0:
        add("info", "Score separation", f"The median defective score is {r['median_bad'] / r['median_good']:.1f}x the median good score ({r['median_bad']:.4g} vs {r['median_good']:.4g}).")

    # ---- training behaviour
    h = r.get("train_info")
    if h:
        if h["epochs_run"] >= h["max_epochs"]:
            add("warn", "Training", f"Training used all {h['max_epochs']} epochs without early stopping, so it may not have converged. Raise epochs.")
        else:
            add("info", "Training", f"Early stopping ended training at epoch {h['epochs_run']} of {h['max_epochs']}; the best epoch was {h['best_epoch']} (val MSE {h['best_val_loss']:.3g}), in {h['train_seconds'] / 60:.1f} min.")
        if h["train_loss_at_best"] > 0 and h["best_val_loss"] / h["train_loss_at_best"] > 1.5:
            add("warn", "Overfitting", f"Validation MSE is {h['best_val_loss'] / h['train_loss_at_best']:.1f}x the training MSE at the best epoch. More augmentation or more good images would help.")
        add("info", "Reconstruction vs detection", "A lower validation loss does not guarantee a better AUROC: an autoencoder that reconstructs everything perfectly also reconstructs defects. Judge epochs and settings by AUROC.")

    # ---- threshold
    op = r["op"]
    expected_above = r["n_val"] * (1 - r["thresh_percentile"] / 100)
    add("info", "Operating point", f"At the {r['thresh_percentile']:g}th-percentile threshold ({r['threshold']:.4g}) the model catches {op['recall']:.0%} of defects ({op['tp']}/{op['tp'] + op['fn']}) and flags {op['false_positive_rate']:.0%} of good boards ({op['fp']}/{op['fp'] + op['tn']}).")
    if expected_above < 3:
        add("warn", "Threshold stability", f"With {r['n_val']} validation images, the {r['thresh_percentile']:g}th percentile rests on about {max(expected_above, 0):.1f} image(s) above it, so it is noisy. Use more validation images, or re-calibrate on real camera captures.")
    if op["false_positive_rate"] > 0.05:
        add("warn", "False alarms", f"{op['false_positive_rate']:.0%} of good test images are flagged. A higher thresh_percentile lowers that at the cost of recall (see tables/threshold_sweep.csv).")
    if op["recall"] < 0.5:
        add("warn", "Missed defects", f"Only {op['recall']:.0%} of defects are caught at this threshold. See images/false_negative/ for what the model misses.")

    # ---- hardest cases
    if r["worst_fn"]:
        add("info", "Hardest missed defects", "Lowest-scoring defective images: " + ", ".join(f"{n} ({s:.3g})" for n, s in r["worst_fn"]) + ". Open them in images/false_negative/.")
    if r["worst_fp"]:
        add("info", "Hardest false alarms", "Highest-scoring good images: " + ", ".join(f"{n} ({s:.3g})" for n, s in r["worst_fp"]) + ". Open them in images/false_positive/.")

    # ---- MCU
    arena_kb = r["arena_est"] / 1024
    add("info", "MCU budget", f"Model {r['int8_kb']:.0f} KB flash (H747: 2 MB). Tensor arena lower bound {arena_kb:.0f} KB; plan for about {arena_kb * 1.5 + 16:.0f} KB and keep it in one RAM bank (the H747's AXI SRAM is 512 KB), leaving room for the camera frame buffer. {r['macs'] / 1e6:.1f} M MACs per inference: measure latency on the board.")
    if arena_kb * 1.5 + 16 > 400:
        add("warn", "Arena size", "The suggested arena is large for a single RAM bank next to a frame buffer. Consider a smaller img_size or fewer channels in the early layers.")

    # ---- data
    add("info", "Data", f"{r['n_train']} training and {r['n_val']} validation good images; {r['n_test']} test images of which {r['n_defective']} are defective.")
    return out
