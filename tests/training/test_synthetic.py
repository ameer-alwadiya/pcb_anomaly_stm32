import numpy as np
import pytest

from pcb_ae.training.augmentation import DAMAGE_WEIGHT, damaged_triple
from pcb_ae.training.synthetic import KINDS, damage


def board():
    return np.random.default_rng(0).random((192, 192), dtype=np.float32)


@pytest.mark.parametrize("kind", KINDS)
def test_each_kind_changes_a_small_part_and_not_its_input(kind):
    x = board(); before = x.copy()
    for s in range(30):
        y = kind(x, np.random.default_rng(s))
        assert y.shape == x.shape and 0 < (np.abs(y - x) > 1e-6).mean() < 0.12
    assert np.array_equal(x, before)


def test_damage_is_valid_and_repeatable():
    a, b = (damage(board(), np.random.default_rng(3)) for _ in range(2))
    assert np.array_equal(a, b) and a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1


def test_target_stays_clean_and_only_damage_is_weighted():
    x = np.stack([board()] * 6)[..., None]
    inp, target, w = damaged_triple(x, 1.0, np.random.default_rng(0))
    assert np.array_equal(target, x) and not np.array_equal(inp, x)
    assert set(np.unique(w)) == {1.0, 1.0 + DAMAGE_WEIGHT} and (w[inp[..., 0] == x[..., 0]] == 1).all()
    assert np.array_equal(damaged_triple(x, 0.0, np.random.default_rng(0))[0], x)
