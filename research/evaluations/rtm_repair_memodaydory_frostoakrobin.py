"""Preserve both future marginals while removing only their association."""

import json

import numpy as np
import rtm_repair_memodaydory_birchsealfinch as c
from rtm_repair_memodaydory_birchsealfinch import a, b, e, g, u, w
from rtm_repair_memodaydory_stonecragjay import f

SEEDS = range(262701001, 262701005)


def two(st, ev, signs):
    # Modes are encoded by (+1,-1). T is the mass after the first orientation update.
    post = st * ev
    early, once, repeat = post / post.sum()
    move = u.hazard(len(signs)) * early
    reverse = move + 0.4 * repeat
    total = early + once + repeat - reverse + reverse[:, ::-1]
    churn = 0.6 * repeat + 0.4 * repeat[:, ::-1] + 0.5 * move[:, ::-1]
    second = u.hazard(1 + len(signs)) * (early - move) + 0.4 * churn
    keep = 1 - 2 * u.rates(signs)
    first = (keep * total) @ np.array([1.0, -1.0])
    mean = first.sum()
    r = np.array([1 + mean, 1 - mean]) * 0.5
    both = []
    lost = []
    for direction in (0, 1):
        k = 1 - 2 * u.rates([*signs, direction])
        mass = k * total + (k[:, ::-1] - k) * second
        later = ((mass * keep) @ np.array([1.0, -1.0])).sum()
        corr = mass.sum()
        both.append([(1 + mean - later - corr) / 4, (1 - mean - later + corr) / 4])
        lost.append(r * (1 - later) / 2)
    return r, np.array(both), np.array(lost)


def evaluate(st, signs, cfg, tabs, bits, pool, calc=two):
    raw = [
        calc(st, ev, [*signs, i])
        for i, tab in zip(bits, tabs, strict=True)
        for ev in tab.sum(2)
    ]
    r, q, cut = (np.stack(x) for x in zip(*raw, strict=True))
    assert np.max(abs(cut.sum(-1) - q.sum(-1))) < 1e-12
    assert np.max(abs(cut - r[:, None] * q.sum(-1, keepdims=True))) < 1e-12
    ref = e.step1(st, signs, tabs, bits)
    assert np.max(abs(r - ref.sum((1, 2, 3)))) < 1e-12
    assert np.max(abs(q - e.joint(ref, signs, bits, False))) < 1e-12
    p = u.mode(st)
    base = g.value(tabs, p, pool)
    prob = tabs.sum(-1) @ p

    def score(v):
        extra = w.continuation(r, v, cfg, False)
        return base + (extra.reshape(3, 2) * prob).sum(1)

    return score(q), score(cut) if c.overlap(pool) else None


def decision(st, signs, cfg, tabs, bits, pool, method):
    args = st, signs, cfg, tabs, bits, pool
    if method == "full":
        return w.choose(*args, "full")
    covered = c.overlap(pool) and len(signs) < 22
    if len(signs) < 22:
        x, y = evaluate(*args)
        i = f.rank(x)
        j = f.rank(y) if covered else i
    else:
        i = j = w.choose(*args, "memory")[0]
    if method == "analytic":
        return j, {}
    return i, {
        "covered": int(covered),
        "switch": int(i != j),
        "turn": int(i != j and i < 2 and j < 2),
        "newcell": int((i == 2) != (j == 2)),
        "diffsign": int(bits[i] != bits[j]),
    }


def batch(seed):
    params = b.fit(seed)
    return [c.compare(seed, k, *params, rule=decision) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
