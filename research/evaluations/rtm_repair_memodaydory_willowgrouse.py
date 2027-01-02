"""Latent old/new regime fitting from paired observable histories only."""

import json
from functools import cache
from itertools import permutations
from random import Random

import numpy as np
import rtm_repair_memodaydory_rainquail as r

K = range(4)
SEEDS = range(45901001, 45901005)
BUDGETS = (1, 4, 16, 64)
UNIFORM = np.full((4, 4), 1 / 16)
SAME = np.eye(4) / 4
REVERSE = SAME[:, ::-1].copy()
CYCLE = np.roll(SAME, 1, axis=1)
PERMS = tuple(np.eye(4)[list(p)] / 4 for p in permutations(K))


@cache
def channel():
    rows, _, cdf = r.table()
    joint = np.asarray(rows, dtype=np.float64) / cdf[0][-1]
    kernel = joint.sum(2)
    assert np.allclose(kernel.sum(0), 1) and kernel.min() > 0
    return kernel, joint, cdf


def unit(a):
    return a / a.sum(axis=-1, keepdims=True)


def logs(rng, states, n):
    cdf = channel()[2]
    return np.array(
        [[r.sample(rng, cdf[int(i)]) for _ in range(n)] for i in states], dtype=np.int64
    )


def evidence(x):
    return unit(np.prod((channel()[0][x] * 1024.0), axis=1))


def paired(rng, count, n=64, mode="reverse"):
    before = np.array([rng.randrange(4) for _ in range(count)])
    if mode == "independent":
        after = np.array([rng.randrange(4) for _ in before])
    else:
        after = {"reverse": 3 - before, "same": before, "cycle": (before + 1) % 4}[mode]
    return logs(rng, before, n), logs(rng, after, n)


def features(x, y):
    return (x[:, :, None] * y[:, None, :]).reshape(len(x), 16)


def score(a, law):
    return float(np.log((a @ law.ravel()) * 16).mean())


def em(a, iters=64):
    pi = np.full(a.shape[1], 1 / a.shape[1])
    prev = -np.inf
    for _ in range(iters):
        v = a * pi
        cur = float(np.log(v.sum(1)).mean())
        assert cur >= prev - 1.0e-11
        prev = cur
        pi = unit(v).mean(0)
    return pi


def fit(x, y, shuffle):
    a = features(x, y)
    law = em(a).reshape(4, 4)
    perm = max(PERMS, key=lambda t: score(a, t))
    return {
        "em": law,
        "permutation": perm,
        "shuffled": em(features(x, y[shuffle])).reshape(4, 4),
        "independent": np.outer(em(x), em(y)),
        "uniform": UNIFORM,
    }


def learn(rng, size=512, n=64, mode="reverse"):
    x, y = paired(rng, size, n, mode)
    return fit(evidence(x), evidence(y), rng.sample(range(size), size))


def trial(seed):
    rng = Random(seed)
    x, y = paired(rng, 512)
    a, b = paired(rng, 256)
    shuffle = rng.sample(range(len(x)), len(x))
    rows = []
    for n in BUDGETS:
        laws = fit(evidence(x[:, :n]), evidence(y[:, :n]), shuffle)
        test = features(evidence(a[:, :n]), evidence(b[:, :n]))
        stats = {}
        for k, pi in laws.items():
            assert abs(pi.sum() - 1) < 1e-12 and pi.min() >= 0
            hits = sum(
                int(row[3 - i] == row.max() and (row == row.max()).sum() == 1)
                for i, row in enumerate(pi)
            )
            stats[k] = {
                "tv": float(np.abs(pi - REVERSE).sum() / 2),
                "correct": hits,
                "gain": score(test, pi),
                "law": pi.tolist(),
            }
        rows.append({"n": n, "arms": stats})
    return {"seed": seed, "rows": rows}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
