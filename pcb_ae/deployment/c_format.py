"""Formatting helpers that turn bytes / arrays into C source text."""
from __future__ import annotations

import numpy as np


def c_bytes(data: bytes, per_line: int = 12) -> str:
    return "\n".join("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + per_line]) + ","
                     for i in range(0, len(data), per_line))


def c_ints(arr: np.ndarray, per_line: int = 24) -> str:
    flat = [str(int(v)) for v in arr.reshape(-1)]
    return "\n".join("  " + ", ".join(flat[i:i + per_line]) + "," for i in range(0, len(flat), per_line))
