"""IBIS. Public controlled trials on three separately wired instruments."""

import json
from itertools import product
from random import Random
from typing import NamedTuple

SEEDS = (1752101, 1752102, 1752103)
S = (-1, 1)
RATES = (25, 29, 23, 26, 25, 29, 25, 23)
MASKS = (5, 6, 4, 8, 13, 13, 14, 12)


class Hardware(NamedTuple):
    order: tuple[int, ...]
    polarity: tuple[int, ...]


def wiring(seed):
    rng = Random(seed)
    first, last = [0, 1, 2], [6, 7]
    rng.shuffle(first)
    rng.shuffle(last)
    return Hardware((*first, 3, 4, 5, *last), tuple(rng.choice(S) for _ in RATES))


def signals(x, y, r, t):
    return (x * r, y * r, r, t, x * r * t, x * r * t, y * r * t, r * t)


def read(hw, control, errors, linked):
    if linked not in (0, 1) or len(errors) != 8:
        raise ValueError("invalid episode")
    bits = signals(*control)
    out = [bits[j] * errors[j] * p for j, p in zip(hw.order, hw.polarity, strict=True)]
    if linked:
        out[5] = out[4]
    return out


def trial(rng, hw, control, linked):
    errors = tuple(1 if rng.randrange(32) < rate else -1 for rate in RATES)
    return read(hw, control, errors, linked)


def device(seed, n=384):
    if n <= 0:
        raise ValueError("no controls")
    rng = Random(f"ibis-controls-{seed}")
    hw = wiring(seed)
    return {
        "seed": seed,
        "rows": [
            [*control, *trial(rng, hw, control, 0)]
            for control in product(S, repeat=4)
            for _ in range(n)
        ],
    }


if __name__ == "__main__":
    if len(set(map(wiring, SEEDS))) != len(SEEDS):
        raise ArithmeticError("duplicated installation")
    print(json.dumps([device(s) for s in SEEDS], sort_keys=True))
