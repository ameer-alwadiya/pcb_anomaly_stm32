import numpy as np

from pcb_ae.scoring import anomaly_scores, fit_error_weights


def _good(n=8):
    """Good boards: large reconstruction error along one edge, small error elsewhere."""
    x = np.zeros((n, 32, 32, 1), np.float32)
    r = np.full_like(x, 0.02)
    r[:, 4:6, :, 0] = 0.4
    return x, r


def test_weights_suppress_usual_errors_and_are_capped():
    w = fit_error_weights(*_good(), patch_size=5, floor=0.5)
    assert w.q.shape == (32, 32, 1) and w.q.dtype == np.uint8 and w.q.min() >= 1
    assert w.values[5, 16, 0] < 0.5 * w.values[25, 16, 0]
    assert w.values.max() <= 2.0 + 1e-5


def test_normalisation_reveals_defect_hidden_by_edges():
    w = fit_error_weights(*_good()).values
    x, r = _good(2)
    r[1, 20:25, 10:15, 0] = 0.23                 # weaker than the usual edge error
    raw, norm = anomaly_scores(x, r), anomaly_scores(x, r, weights=w)
    assert np.isclose(raw[0], raw[1])            # raw score only sees the edge
    assert norm[1] > 1.3 * norm[0]
