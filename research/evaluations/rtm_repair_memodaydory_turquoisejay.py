"""Exact sparse access to invariant partner keys, with a correction ledger."""

import json
from functools import cache

import numpy as np
import rtm_repair_memodaydory_forestplover as f
from rtm_repair_memodaydory_sunmartin import K, g

SEEDS = range(48501001, 48501004)
REP = np.argsort(K[:32])
BITS = (1, 2, 4, 8, 16)


def learn(x):
    _, m, (v, e) = g.factors(x)
    return f.optimize(x, np.r_[v, e, m[0]])[0]


def raw(mask):
    return mask | (mask << 1)


def solve(labels, probs):
    @cache
    def choose(mask, value):
        ids = [j for j in range(32) if j & mask == value]
        mass = sum(probs[i] for i in ids)
        if all(labels[j] == labels[ids[0]] for j in ids):
            return 0.0, 0
        options = []
        for bit in BITS:
            if not mask & bit:
                cost = (raw(bit) & ~raw(mask)).bit_count() * mass
                after = sum(choose(mask | bit, value | q)[0] for q in (0, bit))
                options.append((after + cost, bit))
        return min(options)

    choose(0, 0)
    states = choose.cache_info().currsize
    paths = []
    reached = set()
    for j in range(32):
        mask = 0
        while True:
            reached.add((mask, mask & j))
            step = choose(mask, mask & j)[1]
            if not step:
                break
            mask |= step
        possible = [i for i in range(32) if i & mask == j & mask]
        assert all(labels[k] == labels[j] for k in possible)
        paths.append((int(labels[possible[0]]), raw(mask)))
    choose.cache_clear()
    fixed = []
    for j in range(32):
        mask = 0
        for step in (*BITS, 0):
            if all(labels[k] == labels[j] for k in range(32) if k & mask == j & mask):
                break
            mask |= step
        fixed.append(raw(mask).bit_count())
    return paths, fixed, states, len(reached)


def policy(score, prob):
    paths = []
    latest = []
    count = used = 0
    for row, p in zip(score, prob, strict=True):
        path, base, n, r = solve(g.sign(row).tolist(), p.tolist())
        paths.append(path)
        latest.append(base)
        count += n
        used += r
    return np.array(paths), np.array(latest), count, used


def test(factors, t):
    pi, l, m = factors
    co = m[REP] * pi
    like = l[REP]
    low = np.minimum(co * like.min(0), co * like.max(0)).sum(1)
    hi = np.maximum(co * like.min(0), co * like.max(0)).sum(1)
    box = (low >= 0) | (hi < 0)
    joint = (like * pi) @ like.T
    scores = co @ like.T
    paths, fixed, n, used = policy(scores, joint)
    expected = t[0][np.ix_(REP, REP)] * 4
    assert abs(expected.sum() - 1) < 1.0e-10
    mask = paths[:, :, 1]
    read = np.array([i.bit_count() for i in range(64)])[mask]
    sign = paths[:, :, 0][np.ix_(K, K)] * g.R[:, :1]
    matrix = g.sign(g.matrix(factors))
    assert np.array_equal(sign, matrix)
    can = mask[np.ix_(K, K)]
    reuse = changed = 0
    for j in range(6):
        flip = np.arange(64) ^ (1 << j)
        valid = (can & (1 << j)) == 0
        assert np.array_equal(sign[:, flip][valid], sign[valid]) and np.array_equal(
            can[:, flip][valid], can[valid]
        )
        fixed_sign = sign[:, flip]
        assert np.array_equal(fixed_sign, matrix[:, flip])
        assert np.array_equal(fixed_sign[:, flip], matrix) and np.array_equal(
            fixed_sign[:, flip][:, flip], fixed_sign
        )
        reuse += int(valid.sum())
        changed += int((fixed_sign != sign).sum())
    return {
        "box": float(expected[box].sum()),
        "skip": float(expected[read == 0].sum()),
        "cost": float((expected * read).sum()),
        "latest": float((expected * fixed).sum()),
        "states": n,
        "used": used,
        "reuse": reuse,
        "changed": changed,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    return {
        "seed": seed,
        "env": [
            test(learn(g.generate(rng, law, 2048)[0]), g.truth(law)) for law in g.WORLDS
        ],
    }


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
