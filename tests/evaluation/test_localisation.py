import numpy as np

from pcb_ae.evaluation import localisation_table, worst_patch_on_defect


def test_right_and_wrong_reason():
    x = np.zeros((2, 32, 32, 1), np.float32); r = x.copy()
    x[0, 10, 10] = x[1, 25, 25] = 1.0                    # largest error
    m = np.zeros((2, 32, 32), bool); m[:, 9:12, 9:12] = True
    hit = worst_patch_on_defect(x, r, m, 5)
    assert list(hit) == [True, False]
    t = localisation_table(np.array([0.1, 0.2, 1.0, 1.0]), np.array([0, 0, 1, 1]), np.r_[False, False, hit], 0.5)
    assert t.caught.tolist() == [2, 2] and t.caught_on_defect.tolist() == [1, 1]
