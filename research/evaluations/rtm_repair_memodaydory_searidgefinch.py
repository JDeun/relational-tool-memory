"""Calibrate the actual public answer crossing on a separate population."""

import json

import numpy as np
import rtm_repair_memodaydory_redwoodmartin as i
from rtm_repair_memodaydory_redwoodmartin import a, b, c, t

SEEDS = range(172101001, 172101005)
KEYS = ("joint", "independent")


def cross(v, u, g):
    p = b.d.norm(v)
    ix = np.arange(len(g))
    own = p[ix, g].copy()
    p[ix, g] = -1
    assert np.all(u < 1)
    return (p.max(1) - own) / (1 - u)


def cutoff(gap, cost, cap):
    order = np.argsort(-gap)
    bad = np.flatnonzero(cost[order].cumsum() > cap)
    if not len(bad):
        return 0.0
    edge = gap[order[bad[0]]]
    return float(max(0.0, edge + 1e-9))


def norm(v, u, g, h):
    p = b.d.norm(v)
    p[np.arange(len(u)), g] += h * (1 - u)
    return b.d.norm(p)


def tune(samples, grid=False):
    cost = np.concatenate([1 - u for _, u, _ in samples])
    cap = 0.98 * i.risk(samples, "independent", 0)
    result = [cap]
    for key in KEYS:
        margin = np.concatenate([cross(r[key], u, g) for r, u, g in samples])
        h = cutoff(margin, cost, cap)
        spent = sum(
            float(((1 - u) * (b.d.vote(norm(r[key], u, g, h)) != g)).sum())
            for r, u, g in samples
        )
        assert spent <= cap + 1e-8
        result.extend([h, spent])
    if grid:
        for key in KEYS:
            left, right = 0, len(i.GRID) - 1
            while left < right:
                mid = (left + right) // 2
                if i.risk(samples, key, mid) <= cap:
                    right = mid
                else:
                    left = mid + 1
            result.extend([left, i.risk(samples, key, left)])
    return result


def sample(seed, trained, n):
    return [i.inputs(seed + 3000 + 100 * k, k, n, trained)[:3] for k in range(8)]


def decisions(raw, u, g, params):
    def choose(key, j):
        return t.vote(norm(raw[key], u, g, params[j]))

    return {
        "memory": choose("joint", 1),
        "direct": choose("direct", 1),
        "independent": choose("independent", 3),
        "dynamic": t.vote(raw["joint"]),
        "plain": t.vote(raw["independent"]),
        "recent": t.vote(raw["recent"]),
        "none": t.vote(raw["none"]),
    }


def trial(seed, k, trained, params, n=2048):
    raw, u, g, x, act, err = i.inputs(seed, k, n, trained)
    pred = decisions(raw, u, g, params)
    for label, key, q in (("grid", "joint", 5), ("grid_ind", "independent", 7)):
        pred[label] = t.vote(i.adjust(raw[key], u, g, params[q]))
    return c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "changes": [
                int((pred[k] != pred[j]).sum())
                for k, j in (("memory", "grid"), ("independent", "grid_ind"))
            ],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    params = tune(sample(seed, trained, 1024), True)
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
