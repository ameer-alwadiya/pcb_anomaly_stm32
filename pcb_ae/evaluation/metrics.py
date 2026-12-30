"""Threshold selection and confusion counts."""
from __future__ import annotations

import numpy as np


def choose_threshold(val_scores: np.ndarray, percentile: float) -> float:
    """Threshold from validation GOOD images only (never from test data)."""
    return float(np.percentile(val_scores, percentile))


def confusion(scores: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    pred = (scores > threshold).astype(int)
    return {"tp": int(((pred == 1) & (y == 1)).sum()), "fn": int(((pred == 0) & (y == 1)).sum()),
            "fp": int(((pred == 1) & (y == 0)).sum()), "tn": int(((pred == 0) & (y == 0)).sum())}


def operating_point(c: dict) -> dict:
    """Precision / recall / etc. from confusion counts at the chosen threshold."""
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    div = lambda a, b: float(a / b) if b else 0.0
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {**c, "precision": precision, "recall": recall, "specificity": div(tn, tn + fp),
            "false_positive_rate": div(fp, fp + tn),
            "f1": div(2 * precision * recall, precision + recall), "accuracy": div(tp + tn, tp + tn + fp + fn)}


def threshold_sweep(val_scores: np.ndarray, test_scores: np.ndarray, y: np.ndarray,
                    percentiles=(90, 95, 97.5, 99, 99.5, 99.9, 100)):
    """Threshold from validation GOOD scores at several percentiles, evaluated on the test set."""
    import pandas as pd
    rows = []
    for p in percentiles:
        thr = float(np.percentile(val_scores, p))
        c = operating_point(confusion(test_scores, y, thr))
        rows.append({"val_percentile": p, "threshold": thr, "recall": c["recall"],
                     "false_positive_rate": c["false_positive_rate"], "precision": c["precision"], "f1": c["f1"]})
    return pd.DataFrame(rows)


def by_orientation(scores: np.ndarray, y: np.ndarray, pins_up: np.ndarray | None, threshold: float):
    """AUROC and counts per board orientation, or None if orientation is unknown.

    In pcb1 most defective test boards are pins down and most good ones pins up, so the overall AUROC partly
    rewards telling orientations apart. Within one group that cannot happen.
    """
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    if pins_up is None or not (pins_up >= 0).any():
        return None
    rows = []
    for name, value in (("pins down", 0), ("pins up", 1)):
        m = pins_up == value
        n_bad, n_good = int(y[m].sum()), int((y[m] == 0).sum())
        c = confusion(scores[m], y[m], threshold)
        rows.append({"orientation": name, "good": n_good, "defective": n_bad,
                     "auroc_int8": float(roc_auc_score(y[m], scores[m])) if n_bad and n_good else float("nan"),
                     "defects_caught": c["tp"], "false_alarms": c["fp"]})
    return pd.DataFrame(rows)


def auroc_by_method(x, recon, y, cfg, weights=None) -> dict:
    from sklearn.metrics import roc_auc_score
    from ..config import SCORE_METHODS
    from ..scoring import anomaly_scores
    return {m: float(roc_auc_score(y, anomaly_scores(x, recon, m, cfg.patch_size, cfg.topk_fraction, weights)))
            for m in SCORE_METHODS}
