"""Where the four header pins of pcb1 sit on an aligned board, as fractions of the image size.

Measured on good training boards at 192 x 192. Pins drift by about 3 px, because they are tilted a little.
"""
from __future__ import annotations

import numpy as np

PIN_X = np.array([81, 91, 101, 111]) / 192      # middle of each pin
PIN_PITCH = 10 / 192
PIN_TOP, PIN_BOTTOM = 140 / 192, 181 / 192      # from just below the board edge to past the longest usual tip
CHECK_TOP, CHECK_BOTTOM = 141 / 192, 173 / 192  # part of the pins that is present on every good board
