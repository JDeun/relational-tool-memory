"""Stop separately for fault and path using a mixture likelihood ratio."""

import json
from itertools import product
from math import comb

import numpy as np

SEEDS = range(56601001, 56601017)
ENV = ((0.8, 0.4), (0.4, 0.8))
CAND = list(
    product(
        range(2), range(2), (0.0, 0.25, 0.75, 1.0), (0.25, 0.75, 1.0), (0.25, 0.75, 1.0)
    )
)
SIZES = np.array([16, 64, 256, 1024, 4096, 16384])
CASES = {
    "fixed": (0, 0.75, 1.0, 0.25),
    "fresh": (1, 0.75, 1.0, 0.25),
    "low_fixed": (0, 0.25, 0.25, 0.75),
    "low_fresh": (1, 0.25, 0.25, 0.75),
    "pure": (0, 1.0, 0.75, 1.0),
    "lost": (0, 0.0, 0.75, 0.75),
    "copy": (0, 3 / 13, 13 / 14, 13 / 14),
}


def law(world, mode, w, d, g, copied=False):
    a, b = ENV[world]

    def pm(k, t):
        p = (1 + t) / 2
        if copied:
            return 1 - p if k == 0 else p if k == 3 else 0
        return comb(3, k) * p**k * (1 - p) ** (3 - k)

    def cell(z, k):
        return sum(
            (1 + a * f)
            * (1 + z * f * b)
            / 4
            * (
                pm(k, w * d * f + (1 - w) * g)
                if mode
                else w * pm(k, d * f) + (1 - w) * pm(k, g)
            )
            for f in (-1, 1)
        )

    return np.array([cell(z, k) for z, k in product((-1, 1), range(4))])


P = np.stack([law(*c) for c in CAND])


def keep(counts, p=P):
    log = counts @ np.log(np.where(p > 0, p, 1.0)).T
    log = np.where((counts @ (p == 0).astype(float).T) > 0, -np.inf, log)
    peak = log.max(-1, keepdims=True)
    assert np.isfinite(peak).all()
    mix = peak + np.log(np.exp(log - peak).mean(-1, keepdims=True))
    return np.logical_and.accumulate(log > mix - np.log(20), axis=1), log[:, -1].argmax(
        1
    )


def stop(ok, labels, sizes=SIZES):
    a, b = [ok[:, :, labels == j].any(2) for j in range(2)]
    certain = a ^ b
    idx = certain.argmax(1)
    choice = np.where(certain.any(1), b[np.arange(len(b)), idx].astype(int), -1)
    cost = 3 * sizes[np.where(choice < 0, len(sizes) - 1, idx)]
    return choice, cost


def score(ok, top, table, true, sizes=SIZES):
    out = []
    for col in range(2):
        c, cost = stop(ok, table[:, col], sizes)
        v = true[:, col]
        out.append(
            [
                int((c == v).sum()),
                int(((c >= 0) & (c != v)).sum()),
                int((c < 0).sum()),
                int(cost.sum()),
                int((table[top, col] == v).sum()),
            ]
        )
    return out


def simulate(rng, case, n=32):
    spec = CASES[case]
    worlds = np.ones(n, dtype=int) if case == "copy" else np.arange(n) % 2
    p = np.stack([law(i, *spec, case == "copy") for i in range(2)])
    blocks = []
    for inc in np.diff(np.r_[0, SIZES]):
        blocks.append(
            np.stack([rng.multinomial(inc, t, size=n) for t in p])[worlds, np.arange(n)]
        )
    counts = np.cumsum(np.stack(blocks, 1), axis=1)
    ok, top = keep(counts)
    return score(
        ok,
        top,
        np.array(CAND)[:, :2].astype(int),
        np.column_stack([worlds, np.full(n, spec[0])]),
    )


def study(seeds=SEEDS):
    def trial(rng):
        return {k: simulate(rng, k) for k in CASES}

    return [trial(np.random.default_rng(s)) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
