import numpy as np

from pcb_ae.evaluation import by_orientation


def test_orientation_only_signal_disappears_within_groups():
    y = np.array([0, 0, 0, 1, 1, 0, 1])
    up = np.array([1, 1, 1, 0, 0, 0, 1])
    scores = np.where(up == 0, 2.0, 1.0)                  # the score only knows the orientation
    df = by_orientation(scores, y, up, 1.5).set_index("orientation")
    assert df.loc["pins down", "auroc_int8"] == 0.5 and df.loc["pins up", "auroc_int8"] == 0.5
    assert df.loc["pins down", "false_alarms"] == 1 and df.loc["pins down", "defects_caught"] == 2


def test_unknown_orientation():
    assert by_orientation(np.ones(2), np.array([0, 1]), None, 1.0) is None
    assert by_orientation(np.ones(2), np.array([0, 1]), np.array([-1, -1]), 1.0) is None
