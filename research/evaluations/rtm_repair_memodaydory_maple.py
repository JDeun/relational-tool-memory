"""MAPLE. Controlled raw calibration events from anonymous, rewired devices."""

import json
from itertools import product
from random import Random
from typing import NamedTuple

SIGNS = (-1, 1)
SEEDS = (1742101, 1742102, 1742103)
REPEATS = 1024
# Independent channel accuracies, in thirty-seconds, in physical ABCUVPK order.
CORRECT = (27, 29, 30, 26, 27, 28, 30)


class Hardware(NamedTuple):
    # Anonymous slot i reads order[i], multiplied by signs[i].
    order: tuple[int, ...]
    signs: tuple[int, ...]


def wiring(seed):
    """Public simulator metadata. Never passed to the learner."""
    rng = Random(seed)
    primary = list(range(3))
    probes = list(range(3, 7))
    rng.shuffle(primary)
    rng.shuffle(probes)
    return Hardware(tuple(primary + probes), tuple(rng.choice(SIGNS) for _ in CORRECT))


def sample(rng, hardware, r, x, y):
    """One episode's potential responses. Blind policies may reveal only chosen probes."""
    if any(value not in SIGNS for value in (r, x, y)):
        raise ValueError("controls must be signs")
    f = 1 if rng.randrange(16) < (3 if r == -1 else 5) else -1
    a, b = (x * f, y) if r == -1 else (x, y * f)
    clean = (a, b, x * y * f, x, y, x * y, r)
    physical = tuple(
        z if rng.randrange(32) < p else -z for z, p in zip(clean, CORRECT, strict=True)
    )
    return tuple(
        physical[k] * s for k, s in zip(hardware.order, hardware.signs, strict=True)
    )


def calibrate(seed, repeats=REPEATS):
    """The zero-based row position is the stable original ID within this device."""
    if repeats < 1:
        raise ValueError("at least one replicate required")
    device = wiring(seed)
    rng = Random(f"maple-controls-{seed}")
    rows = [
        [r, x, y, *sample(rng, device, r, x, y)]
        for r, x, y in product(SIGNS, repeat=3)
        for _ in range(repeats)
    ]
    return {"seed": seed, "rows": rows}


def run():
    if len(set(map(wiring, SEEDS))) != len(SEEDS):
        raise ArithmeticError("duplicate hardware")
    return [calibrate(seed) for seed in SEEDS]


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
