import numpy as np

from pcb_ae.data.subsets import dev_mask


def test_halves_are_balanced_and_fixed():
    types = ["good"] * 20 + ["bent"] * 8 + ["melt"] * 12
    up = np.array([1, 0] * 10 + [0] * 20)
    names = [str(i) for i in range(40)]
    dev = dev_mask(names, types, up)
    assert np.array_equal(dev, dev_mask(names, types, up))
    for t, n in (("good", 10), ("bent", 4), ("melt", 6)):
        assert dev[np.array(types) == t].sum() == n
    assert dev[:20][up[:20] == 0].sum() == 5
