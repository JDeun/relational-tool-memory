"""Recover anonymous injection sites or abstain with simultaneous rectangular bounds."""

import json
from itertools import permutations, product

import numpy as np

SEEDS = range(55211001, 55211033)
PERMS = np.array(list(permutations(range(4))))
ENV = np.repeat(np.arange(2), len(PERMS))
ROLE = np.tile(PERMS, (2, 1))
MID = (ROLE == 1).argmax(1)
BASE = np.array(
    [
        [[0, 0, 0.75], [a, b, 0], [1, 0.375, 0], [0, 0, 0]]
        for a, b in ((0.75, 0.5), (0.5, 0.75))
    ]
)
DIR = BASE[ENV[:, None], ROLE]
NONZERO = DIR != 0
SAFE = np.where(NONZERO, DIR, 1)
PARENT = np.array(list(product((-1, 1), repeat=4)))
S, F, R, E = PARENT.T
SIZES = (128, 1024, 8192)


def sample(rng, n, world, mode):
    pf, pr = [(0.125, 0.25), (0.25, 0.125)][world]
    law = (
        0.5
        * np.where(F < 0, pf, 1 - pf)
        * np.where(R < 0, pr, 1 - pr)
        * np.where(E < 0, 0.125, 0.875)
    )
    count = rng.multinomial(n, law)
    middle = F
    if mode == "missing":
        middle = 0 * F
    if mode == "mixed":
        middle = 7 * F / 17 + 10 / 17
    # Conditional count of UD=+1 integrates the random sign and transmission.
    perm = rng.permutation(4)
    gain = rng.uniform(0.60, 0.95, size=4)
    response = np.array([S * F, middle, np.ones(16), np.zeros(16)]).T[:, perm] * gain
    signed = 2 * rng.binomial(count[:, None], 0.5 * (1 + response)) - count[:, None]
    stats = signed.T @ np.stack([np.ones(16), F * R, S * F * E], 1) / n
    truth = int((perm == 1).argmax()) if mode == "normal" else -1
    return stats, truth


def infer(x, n):
    hat = np.clip((DIR * x).sum(-1) / np.maximum(1.0e-10, (DIR**2).sum(-1)), 0, 1)
    dist = ((DIR * hat[:, :, None] - x) ** 2).sum((1, 2))
    idx = dist.argmin()
    radius = np.sqrt(2 * np.log(24 / 0.05) / n)
    lo = np.maximum(0, np.where(NONZERO, (x - radius) / SAFE, -np.inf).max(-1))
    hi = np.minimum(1, np.where(NONZERO, (x + radius) / SAFE, np.inf).min(-1))
    ok = (lo <= hi).all(1) & np.all(NONZERO | (np.abs(x) <= radius), axis=(1, 2))

    def unique(a):
        choice = np.unique(a[ok])
        return int(choice[0]) if len(choice) == 1 else -2

    return int(ENV[idx]), int(MID[idx]), unique(ENV), unique(MID), int(not ok.any())


def trial(rng, n, w, mode):
    x, mid = sample(rng, n, w, mode)
    a, b, c, d, none = infer(x, n)
    return list(
        map(
            int,
            [
                a == w,
                b == mid,
                c == w,
                c >= 0 and c != w,
                c < 0,
                d == mid,
                d >= 0 and d != mid,
                d < 0,
                none,
            ],
        )
    )


def study(seeds=SEEDS):
    def one(s):
        rng = np.random.default_rng(s)
        return {
            m: [
                np.sum(
                    [trial(rng, n, i, m) for i in range(2) for _ in range(16)], axis=0
                ).tolist()
                for n in SIZES
            ]
            for m in ("normal", "missing", "mixed")
        }

    return [one(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
