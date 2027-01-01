import numpy as np
import pytest

from pcb_ae.config import Config
from pcb_ae.data.pins import PIN_X
from pcb_ae.evaluation.pin_check import pin_scores, pin_table
from pcb_ae.training.augmentation import damaged_triple
from pcb_ae.training.synthetic import damage_pins


def board(n=192, shift=0, skip=None):
    x = np.full((n, n), 0.35, np.float32)
    for p, c in enumerate((PIN_X * n).round().astype(int)):
        if p != skip:
            x[int(0.72 * n):int(0.93 * n), c + shift - 1:c + shift + 1] = 0.7
    return x


@pytest.mark.parametrize("n", (192, 256))
def test_missing_pin_lowers_the_score_and_a_small_shift_does_not(n):
    x = np.stack([board(n), board(n, shift=1)] + [board(n, skip=p) for p in range(4)])[..., None]
    s = pin_scores(x)
    assert (s[:2] > 0.2).all() and (s[2:] < 0.05).all()


def test_pin_damage_is_seen_by_the_check_and_stays_in_the_pin_area():
    x = board(); before = x.copy()
    y = np.stack([damage_pins(x, np.random.default_rng(s)) for s in range(200)])
    assert np.array_equal(x, before) and np.array_equal(y[:, :130], np.broadcast_to(x[:130], (200, 130, 192)))
    assert (np.abs(y - x).max((1, 2)) > 0.1).all()
    assert (pin_scores(y[..., None]) < 0.15).mean() > 0.9


def test_pin_share_zero_keeps_the_old_random_sequence():
    x = np.stack([board()] * 4)[..., None]
    a, b = (damaged_triple(x, 0.8, np.random.default_rng(1), *extra)[0] for extra in ((), (0.0,)))
    assert np.array_equal(a, b)
    assert not np.array_equal(damaged_triple(x, 0.0, np.random.default_rng(1), 1.0)[0], x)


def test_table_and_config():
    t = pin_table(np.array([1, 0, 0, 0], bool), np.array([0, 1, 0, 1], bool), np.array([1, 1, 0, 0])).set_index("check")
    assert t.loc["either", ["caught", "false_alarms"]].tolist() == [2, 1]
    with pytest.raises(ValueError):
        Config(pin_check=True)
    with pytest.raises(ValueError):
        Config(pin_check=True, align_boards=True, img_size=96)
