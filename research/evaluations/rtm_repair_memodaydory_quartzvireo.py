"""Discovery of a shared parity from repeated independent noisy tools."""

import json
from itertools import combinations, product

import numpy as np

SEEDS = range(101501001, 101501005)
S = np.array(list(product([-1, 1], repeat=4)))
RULES = [(s, j) for n in (2, 3, 4) for s in combinations(range(4), n) for j in (-1, 1)]
C = np.array([S[:, s].prod(1) * j for s, j in RULES])
P = (1 + C) / 16


def channel(count, r=0.75, cancel=0.0):
    y = np.array(list(product([-1, 0, 1], repeat=count))).reshape(3**count, count)
    terms = np.where(
        y == 0, cancel, (1 - cancel) * (1 + r * y * S[:, None, :count]) / 2
    )
    return terms.prod(2)


def exact():
    res = []
    for c in (0.0, 0.2):
        for m in range(5):
            p = P @ channel(m, cancel=c)
            assert np.allclose(p.sum(1), 1)
            tv = abs(p[1::2] - p[::2]).sum(1) / 2
            expected = [
                (0.75 * (1 - c)) ** len(s) if max(s) < m else 0 for s, j in RULES[::2]
            ]
            assert np.allclose(tv, expected)
            res.append(tv.round(10).tolist())
    return res


def trial(seed, n=128):
    rng = np.random.default_rng(seed)
    out = np.zeros((2, 3, len(P)), int)
    # Cases indexed by true rule only for simulation and scoring.
    letters = np.array([8, 4, 2, 1])
    laws = [
        np.log(
            P
            @ channel(k)[
                :, np.all(np.array(list(product([-1, 0, 1], repeat=k))) != 0, axis=1)
            ]
        ).T
        for k in (3, 4)
    ]
    for i, p in enumerate(P):
        x = S[rng.choice(16, size=(n, 128), p=p)]
        y = x * (1 - 2 * (rng.random(x.shape) < 0.125))
        code = (y > 0) @ letters
        for a, lik in enumerate(laws):
            score = lik[code // (2 - a)].cumsum(axis=1)
            out[a, :, i] = (np.round(score[:, [7, 31, 127]], 10).argmax(-1) == i).sum(0)
    return out


def study(seeds=SEEDS):
    return {"tv": exact(), "counts": sum(trial(seed) for seed in seeds).tolist()}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
