"""Fixed timing sample, verified independently against the R9571 transcript."""

import numpy as np


def plan():
    rng = np.random.default_rng(957201)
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
                8,
                0,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                0,
                8,
                0,
                8,
                8,
                8,
                8,
                0,
                8,
                8,
                0,
                8,
            ],
            np.uint8,
        ),
        "order": np.stack([rng.permutation(8) for _ in range(32)]),
    }
