"""Calibrate a common channel independently before a prospective signed test."""

import json
from math import comb

import numpy as np

SEEDS = range(76701001, 76701013)
KINDS = (
    "forward",
    "reverse",
    "common",
    "mix",
    "negative",
    "inhibit",
    "inverted",
    "drift",
    "reset",
)


def reject(n, k):
    if 2 * k <= n:
        return False
    term = comb(n, k)
    total = term
    limit = 1 << n
    while k < n and total * 100 < limit:
        term = term * (n - k) // (k + 1)
        total += term
        k += 1
    return total * 100 < limit


def signs(rng, p, n):
    return np.where(rng.random(n) < p, -1, 1)


def draw(rng, kind, n=8192):
    def noise(q):
        return signs(rng, q, n)

    init = -1 if kind in ("negative", "inverted") else 1
    known = signs(rng, 0.5, 9)
    sensed = known * signs(rng, 0.1, 9) * init
    calibration = int(np.sign(known @ sensed))
    polarity = -1 if kind == "drift" else init
    s = noise(0.5)
    natural = s * noise(1 / 6)
    now = s * noise(0.5 if kind == "reset" else 0.1)
    u = noise(0.5)
    force = noise(0.5)
    branch = noise(1 / 6)
    ordinary = (now * force * branch, u, now * u * branch)
    if kind in ("inhibit", "inverted", "reset"):
        raw = now * np.where(branch > 0, u, -force)
    elif kind == "mix":
        raw = np.choose(rng.integers(3, size=n), ordinary)
    else:
        raw = ordinary[{"reverse": 1, "common": 2}.get(kind, 0)]
    measured = raw * noise(0.1) * polarity
    arrived = (rng.random(n) < 0.7) & (rng.random(n) < 0.85)
    pair = (natural * force * measured)[arrived]
    count = len(pair)
    k = int((pair < 0).sum())
    aligned = k if calibration == 1 else count - k
    return [
        count,
        k,
        aligned,
        int(reject(count, k)),
        int(reject(count, aligned)),
        int(calibration == init),
    ]


def trial(seed):
    rng = np.random.default_rng(seed)
    return {k: draw(rng, k) for k in KINDS}


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
