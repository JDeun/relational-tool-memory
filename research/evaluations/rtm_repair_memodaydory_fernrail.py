"""Aggregate correction locations and paired target outcomes without pruning rules."""

import json
from functools import cache

import numpy as np
import rtm_repair_memodaydory_sprucelark as s

SEEDS = range(59001001, 59001009)
FLIPS = np.r_[0, 1 << np.arange(8)]


@cache
def atoms(n):
    keys = np.array(s.m.atoms(n))
    degree = s.sizes(n)[keys]
    mass = np.array(
        [h ** (degree - 2) * 5 ** (n - degree) for h in (1, 3, 7)], dtype=np.int64
    )
    assert max(map(int, mass.sum(1))) ** 2 < 2**63
    return keys, mass


def packet(rng, env):
    (n, t, x, _, base, y), (label, _, _) = s.scene(rng, env)
    return (n, t, x, base, y), label


def edit(fields, j):
    n, t, x, b, y = fields
    return n, t, x, b, y ^ (np.arange(1, 9) == j)


def codes(fields):
    n, t, x, b, y = fields
    keys, weights = atoms(n)
    linear = (b[0] ^ b[1:]) @ (1 << np.arange(n))

    def offset(v):
        return b[0] ^ (s.sizes(n)[v & linear] & 1)

    residual = y ^ offset(x)
    observed = (keys[:, None] & x) == keys[:, None]
    active = (keys[:, None] & t) == keys[:, None]
    sig = observed @ (1 << np.arange(8))
    q = (active[:, :1] ^ active[:, 1:]) @ np.array([2, 1])
    r = offset(t)
    adj = int((r[0] ^ r[1:]) @ np.array([2, 1]))
    goal = int(residual @ (1 << np.arange(8))) ^ FLIPS
    return weights, 4 * sig + q, (goal[:, None] * 4 + (adj ^ np.arange(4))), residual


def fold(w, sig, target):
    pos = np.unique(sig)
    hist = np.zeros((len(w), 1024), np.int64)
    np.add.at(hist.T, sig, w.T)
    first = hist[:, target]
    pair = hist[:, target[:, :, None] ^ pos] @ hist[:, pos][:, None, :, None]
    pair = pair[..., 0]
    pair -= (target == 0) * (w * w).sum(1)[:, None, None]
    assert (pair >= 0).all() and not (pair % 2).any()
    return first, pair


def expand(w, sig, target):
    a, b = np.triu_indices(len(sig), 1)
    ref = np.zeros((2, len(w), 1024), np.int64)
    np.add.at(ref[0].T, sig, w.T)
    np.add.at(ref[1].T, sig[a] ^ sig[b], (2 * w[:, a] * w[:, b]).T)
    return ref[0][:, target], ref[1][:, target]


def normalize(w, one, two):
    u = w.sum(1)
    v = u**2 - (w * w).sum(1)
    x, y = one / u[:, None, None], two / v[:, None, None]
    return np.concatenate([(1 - r) * x + r * y for r in (0.2, 0.5, 0.8)])


def infer(fields):
    w, sig, goal, res = codes(fields)
    return normalize(w, *fold(w, sig, goal)), res


def case(rng, n):
    clean, label = packet(rng, (n, 0.6, 0.8))
    loc = int(rng.integers(1, 9)) if rng.random() < 0.5 else 0
    w, sig, goal, _ = codes(edit(clean, loc))
    x = fold(w, sig, goal)
    y = expand(w, sig, goal)
    assert all(np.array_equal(a, b) for a, b in zip(x, y, strict=True))
    p = normalize(w, *x)
    assert np.all(p[:, loc, label] > 0)
    return [loc != 0, bool(p[:, 0].sum() == 0), int((p.sum((0, 2)) > 0).sum())]


def study(seeds=SEEDS):
    def trial(rng):
        return [[case(rng, n) for _ in range(4)] for n in range(5, 9)]

    return [trial(np.random.default_rng(t)) for t in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
