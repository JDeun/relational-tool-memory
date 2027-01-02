"""Vary dependence in planning while preserving every current answer score."""

import json

import numpy as np
import rtm_repair_memodaydory_stonecragjay as b
from rtm_repair_memodaydory_stonecragjay import a, e, g, h, u, w

SEEDS = range(262501001, 262501005)
ARMS = (*h.ARMS, "separate")


def product(state):
    return state.sum(-1, keepdims=True) * u.mode(state)


def overlap(pool):
    return np.array_equal(pool[:4].any(0), pool[4:].any(0))


def check(state, cut, tabs, pool):
    def vector(s):
        return (tabs * u.mode(s)[:, None]).reshape(3, 2, 8) @ pool

    assert np.max(abs(vector(state) - vector(cut))) < 1e-12
    assert (
        np.max(
            abs(g.value(tabs, u.mode(state), pool) - g.value(tabs, u.mode(cut), pool))
        )
        < 1e-12
    )


def decision(st, signs, cfg, tabs, bits, pool, method):
    def sel(x, ref=False):
        return w.choose(x, signs, cfg, tabs, bits, pool, "full" if ref else "memory")[0]

    if method == "full":
        return sel(st, True), {}
    same = overlap(pool)
    cut = product(st) if same else st
    if method == "analytic":
        return sel(cut), {}
    i = sel(st)
    check(st, cut, tabs, pool)
    j = sel(cut) if same else i
    return i, {
        "covered": int(same),
        "switch": int(i != j),
        "turn": int(i != j and i < 2 and j < 2),
        "newcell": int((i == 2) != (j == 2)),
        "diffsign": int(bits[i] != bits[j]),
    }


def compare(seed, k, counts, tables, widths, rule=decision):
    logs = [
        b.collect(seed, 4, k, counts, tables, lambda *args, t=t: rule(*args, t))
        for t in ("memory", "analytic", "full")
    ]
    x, y, z = e.h.sessions(logs, widths, ("separate",))
    h.annotate(x, logs[0][0], widths)
    for (row, ids, _), (other, ref, _) in zip(x, z, strict=True):
        assert row[2] == other[2] and np.array_equal(row[7], other[7])
        assert ids["memory"] == ref["separate"]
    return g.compare([x, y, z], ARMS, "analytic", seed, k)


def batch(seed):
    params = b.fit(seed)
    return [compare(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
