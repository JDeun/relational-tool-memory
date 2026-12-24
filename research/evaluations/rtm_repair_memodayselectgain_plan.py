"""Timing ticks copied from R9587. Verified again against the SQL record."""

import numpy as np


def plan():
    rng = np.random.default_rng(958701)
    return {
        "tick": np.array(
            [
                0,
                8,
                0,
                0,
                0,
                0,
                8,
                0,
                8,
                0,
                0,
                8,
                8,
                8,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                8,
                8,
                0,
                8,
                0,
                0,
                0,
                8,
                8,
                8,
            ],
            np.uint8,
        ),
        "order": np.stack([rng.permutation(12) for _ in range(32)]),
    }
