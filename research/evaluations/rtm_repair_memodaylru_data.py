"""Finite-capacity schedules registered before the time and energy results."""

import numpy as np
import rtm_repair_memodaymirror_data as prior

io, PINS = prior.io, prior.PINS
REG = "b4767b760827f770e6f3b47d2e01e77cead088ce"
NAMES = ("score", "verify")
CAPS = (0, 1, 4, 8, 16, 32, 48, 64)
SEED = 863901


def file(n, label):
    if n not in (8639, 8640) or label != NAMES[n - 8639]:
        raise ValueError("Unknown LRU run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaylru-{label}.json"


def read(n):
    if n not in (8639, 8640):
        raise ValueError("Unknown LRU run")
    return io.load(file(n, NAMES[n - 8639]), PINS[n])


def orders():
    rng = np.random.default_rng(SEED)
    return np.stack(
        [
            prior.permutation(),
            np.arange(256).reshape(64, 4).T.ravel(),
            *(rng.permutation(256) for _ in range(4096)),
        ]
    )
