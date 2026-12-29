"""Measure the calibration size effect on identical successor requests."""

import json

import numpy as np
import rtm_repair_memodaydory_searidgefinch as q
from rtm_repair_memodaydory_searidgefinch import a, c, i

SEEDS = range(172301001, 172301005)
SIZES = (256, 1024, 4096)


def prefix(samples, n):
    return [
        ({k: v[: 2 * n] for k, v in r.items()}, u[: 2 * n], g[: 2 * n])
        for r, u, g in samples
    ]


def levels(seed, trained, sizes=SIZES):
    samples = q.sample(seed, trained, max(sizes))
    return [q.tune(prefix(samples, n)) for n in sizes]


def trial(seed, k, trained, params, n=2048):
    raw, u, g, x, act, err = i.inputs(seed, k, n, trained)
    pred = q.decisions(raw, u, g, params[-1])
    for key, p in zip(("small", "medium"), params[:2]):
        other = q.decisions(raw, u, g, p)
        assert np.array_equal(other["direct"], other["memory"])
        pred[key] = other["memory"]
        pred[key + "_ind"] = other["independent"]
    return c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "changes": [
                int((pred[j] != pred[k]).sum())
                for j, k in (
                    ("memory", "small"),
                    ("memory", "medium"),
                    ("independent", "small_ind"),
                    ("independent", "medium_ind"),
                )
            ],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    params = levels(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
