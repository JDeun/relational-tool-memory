"""Device-level tests of the three ordinary mechanisms with signed controls."""

import json
import random

SEEDS = range(75501001, 75501013)
MODES = (
    "forward",
    "reverse",
    "common",
    "mix",
    "inhibit",
    "shuffle",
    "reset",
    "polarity",
)


def test(n, k):
    term = 1
    total = 0
    for j in range(n - k + 1):
        total += term
        term = term * (n - j) // (j + 1)
    return total * 100 < 2**n


def trial_one(rng, mode):
    def fair():
        return 2 * rng.randrange(2) - 1

    def bit(err):
        return -1 if rng.random() < err else 1

    data = []
    for _ in range(2048):
        kind = rng.choice(MODES[:3]) if mode == "mix" else mode
        signs = [fair() for _ in range(4)]
        i = rng.randrange(4)
        s = signs[i]
        natural = s * bit(1 / 6)
        s *= bit(0.5 if mode == "reset" else 0.1)
        u, d = fair(), fair()
        noise = bit(1 / 6)
        if kind in ("forward", "polarity"):
            raw = s * noise * d
        elif kind in ("inhibit", "reset", "shuffle"):
            raw = s * (u if noise == 1 else -d)
        elif kind == "reverse":
            raw = u
        else:
            raw = s * noise * u
        reading = raw * bit(0.1) * (-1 if mode == "polarity" else 1)
        data.append(
            (
                natural if rng.random() < 0.7 else 0,
                d * reading if rng.random() < 0.85 else 0,
            )
        )
    first, second = zip(*data, strict=True)
    if mode == "shuffle":
        first = first[1:] + first[:1]
    vals = [a * b for a, b in zip(first, second, strict=True) if a * b]
    n = len(vals)
    k = vals.count(-1)
    return [n, k, int(test(n, k))]


def trial(seed):
    rng = random.Random(seed)
    return {k: trial_one(rng, k) for k in MODES}


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
