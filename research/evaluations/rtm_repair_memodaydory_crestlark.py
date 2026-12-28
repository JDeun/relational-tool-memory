"""Fresh paired trials with a bootstrap over complete fitted models."""

import json

import numpy as np
import rtm_repair_memodaydory_amberswift as a

SEEDS = range(84701001, 84701025)
ARMS = ("infostop48", "cycle48", "cyclestop48")


def paired(rows, ix, key):
    def values(name):
        hits = np.array([[s["scores"][name][2] for s in r] for r in rows])
        usage = np.array([sum(s["count"][name] for s in r) for r in rows])
        return hits, usage

    n, m = len(rows), len(rows[0])
    mine, left = values(ARMS[0])
    ref, right = values(key)
    delta = mine - ref
    sums = delta.sum(1)
    env = delta.sum(0)
    rate = 100 * sums[ix].mean(1) / (m * 1024)
    ratio = left[ix].sum(1) / right[ix].sum(1)
    return {
        "hits": [int(mine.sum()), int(ref.sum())],
        "cost": [int(left.sum()), int(right.sum())],
        "env": env.tolist(),
        "loeo": float(100 * (env.sum() - env.max()) / ((m - 1) * 1024 * n)),
        "estimate": float(100 * sums.sum() / (m * 1024 * n)),
        "lower": float(np.quantile(rate, 0.05)),
        "upper": float(np.quantile(ratio, 0.95)),
    }


def study(seeds=SEEDS):
    rows = [a.trial(seed) for seed in seeds]
    resample = np.random.default_rng(seeds[0] + 40000).integers(
        len(seeds), size=(20000, len(seeds))
    )
    return {
        "rows": [
            [{k: [s["scores"][k][:3], s["count"][k]] for k in ARMS} for s in r]
            for r in rows
        ],
        "paired": {k: paired(rows, resample, k) for k in ARMS[1:]},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
