"""Per-image result pictures: input | reconstruction | error map | overlay, sorted into outcome folders."""
from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw

OUTCOMES = ("true_positive", "false_negative", "false_positive", "true_negative")


def _gray3(a):
    return np.repeat((np.clip(a, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=-1)


def composite(x, r, vmax: float, header: str, panel_px: int = 192, weights=None) -> Image.Image:
    x2, r2 = x[..., 0], r[..., 0]
    w = 1.0 if weights is None else weights[..., 0]
    err = np.clip((x2 - r2) ** 2 * w / vmax, 0, 1)
    heat = (colormaps["inferno"](err)[..., :3] * 255).astype(np.uint8)
    base = _gray3(x2).astype(np.float32)
    overlay = (base * (1 - 0.6 * err[..., None]) + np.array([255, 0, 0]) * 0.6 * err[..., None]).astype(np.uint8)
    row = np.concatenate([_gray3(x2), _gray3(r2), heat, overlay], axis=1)
    scale = max(1, panel_px // x2.shape[0])
    img = Image.fromarray(row).resize((row.shape[1] * scale, row.shape[0] * scale), Image.NEAREST)
    canvas = Image.new("RGB", (img.width, img.height + 30), (24, 24, 24))
    canvas.paste(img, (0, 30))
    d = ImageDraw.Draw(canvas)
    d.text((4, 3), header, fill=(235, 235, 235))
    for i, label in enumerate(("input", "reconstruction", "error", "overlay")):
        d.text((4 + i * img.width // 4, 16), label, fill=(150, 150, 150))
    return canvas


def save_test_images(run, cfg, X, recon, y, scores, threshold, names, weights=None):
    """Write one PNG per test image (INT8 pipeline) into images/<outcome>/.
    Returns (counts per outcome, {outcome: [paths, hardest first]})."""
    pred = (scores > threshold).astype(int)
    outcome = np.where(y == 1, np.where(pred == 1, "true_positive", "false_negative"),
                       np.where(pred == 1, "false_positive", "true_negative"))
    vmax = max(float(np.percentile((X - recon) ** 2 * (1.0 if weights is None else weights), 99.5)), 1e-6)     # common colour scale for comparability
    counts, files = {}, {}
    for oc in OUTCOMES:
        ids = np.where(outcome == oc)[0]
        ids = ids[np.argsort(np.abs(scores[ids] - threshold))]         # hardest (closest to threshold) first
        if cfg.max_saved_images > 0:
            ids = ids[:cfg.max_saved_images]
        d = run.images / oc
        if len(ids):
            d.mkdir(parents=True, exist_ok=True)
        files[oc] = []
        for i in ids:
            name = (names[i] if names else f"img{i}").rsplit(".", 1)[0]
            verdict = "defective" if pred[i] else "good"
            head = f"{name}  truth={'defective' if y[i] else 'good'}  score={scores[i]:.4g}  thr={threshold:.4g}  -> {verdict}"
            path = d / f"{i:04d}_{name}_{scores[i]:.4g}.png"
            composite(X[i], recon[i], vmax, head, weights=weights).save(path)
            files[oc].append(path)
        counts[oc] = int(len(ids))
    return counts, files
