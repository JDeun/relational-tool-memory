"""BARLEY. Measure linked pairs under source and device replacements."""

import json
from itertools import permutations
from random import Random

GROUPS = tuple(permutations((0, 1, 2))) + ((1, 1, 1),)
REPEATS = 16
SIZE = 512
SEED = 1781100


def latent(rng, half_units):
    """Retain with probability half_units/2, otherwise redraw a fair bit."""
    if half_units not in (0, 1, 2):
        raise ValueError("invalid retention")
    old = rng.getrandbits(1)
    return old, old if rng.getrandbits(1) < half_units else rng.getrandbits(1)


def pair(rng, device, source):
    t, u = latent(rng, device)
    s, v = latent(rng, source)
    # Picking either sign fairly gives conditional mean (T+S)/2.
    d = (t, s)[rng.getrandbits(1)]
    e = (u, v)[rng.getrandbits(1)]
    return str(2 * d + e)


def sample(rng, group, n):
    return [
        {
            arm: "".join(pair(rng, t, s) for _ in range(n))
            for arm, t, s in (
                ("passive", i, 2 - i),
                ("fresh", i, 0),
                ("swap", 0, 2 - i),
            )
        }
        for i in group
    ]


def generate():
    return {
        "first_seed": SEED,
        "pairs": SIZE,
        "repeats": REPEATS,
        "order": ["--", "-+", "+-", "++"],
        "observations": [
            [sample(Random(SEED + i * REPEATS + j), g, SIZE) for j in range(REPEATS)]
            for i, g in enumerate(GROUPS)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(generate(), sort_keys=True, separators=(",", ":")))
