import numpy as np

from pcb_ae.deployment import c_bytes, c_ints


def test_c_bytes():
    assert c_bytes(bytes([0, 255]), per_line=12) == "  0x00, 0xff,"


def test_c_ints_wraps_lines():
    out = c_ints(np.arange(5, dtype=np.int8), per_line=2)
    assert out.splitlines() == ["  0, 1,", "  2, 3,", "  4,"]
