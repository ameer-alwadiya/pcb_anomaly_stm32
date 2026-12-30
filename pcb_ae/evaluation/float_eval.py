"""Evaluation of the float Keras model."""
from __future__ import annotations

from sklearn.metrics import roc_auc_score

from ..config import SCORE_METHODS, Config
from ..data import Splits
from ..scoring import anomaly_scores, make_scorer


def evaluate_float(model, splits: Splits, cfg: Config, weights=None):
    """Return (reconstructions, scores for cfg.score_method, {method: AUROC})."""
    recon = model.predict(splits.X_test, batch_size=64, verbose=0)
    aucs = {}
    for m in SCORE_METHODS:
        s = anomaly_scores(splits.X_test, recon, m, cfg.patch_size, cfg.topk_fraction, weights)
        aucs[m] = float(roc_auc_score(splits.y_test, s))
        print(f"float AUROC ({m:8s}): {aucs[m]:.3f}")
    scores = make_scorer(cfg, weights)(splits.X_test, recon)
    return recon, scores, aucs
