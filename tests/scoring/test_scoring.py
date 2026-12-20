import numpy as np

from pcb_ae.scoring import anomaly_scores


def _pair():
    x = np.zeros((2, 16, 16, 1), np.float32)
    r = x.copy()
    r[1, 4:6, 4:6, 0] = 1.0           # small defect in image 1
    return x, r


def test_all_methods_rank_defect_higher():
    x, r = _pair()
    for m in ("mean", "patchmax", "topk"):
        s = anomaly_scores(x, r, m)
        assert s[1] > s[0] == 0.0, m


def test_topk_is_mean_of_worst_pixels():
    x, r = _pair()
    s = anomaly_scores(x, r, "topk", topk_fraction=4 / 256)
    assert np.isclose(s[1], 1.0)      # the 4 worst pixels all have error 1
