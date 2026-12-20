"""R6250. Cross the positions of onset and recovery without changing the reader."""

from itertools import product

import numpy as np
import rtm_repair_timing_detail as timing

io = timing.io
PINS = timing.PINS
REG = "400dafec6c8679ae9d39be37e3ae43a750a72822"
DEST = timing.train.data.file(6250, "phase-design")


def report():
    offsets = np.array(list(product(range(4), repeat=2)))
    windows = offsets + [16, 40]
    return {
        "run": 6250,
        "registration": REG,
        "sources": [PINS[6245], PINS[6246]],
        "layout": "Onset and return offsets in an inspection block. Windows are zero based and half open. Matched length is 24.",
    }, {
        "offsets": offsets,
        "windows": windows,
        "matched": offsets[:, 0] == offsets[:, 1],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
