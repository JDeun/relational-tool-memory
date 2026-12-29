"""Split evidence between proposing and validating a condition."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnwillowgull as b
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(199101001, 199101005)


def nominate(seed, R, port):
    votes = next(b.sample(seed, R, port, False, 3, n=48))
    return b.w.largest(votes / 48.0)


def check(seed, R, port):
    ref = nominate(seed, R, port)
    sums = np.zeros(6)
    for i, x in enumerate(b.sample(seed, R, port, True, 4, n=144), 1):
        n = i * 48
        sums += x
        conf = np.abs(sums / n) > np.sqrt(2.0 * np.log(36 / 0.025) / n)
        if ref is not None:
            j, rev = ref
            if (1.0 - 2.0 * rev) * sums[j] / n > np.sqrt(2.0 * np.log(3 / 0.025) / n):
                conf[j] = True
        candidates = np.flatnonzero(conf)
        if len(candidates) == 1:
            j = int(candidates[0])
            return (j, bool(sums[j] < 0)), ref, n
    return None, ref, n


def prepare(seed, k):
    w = b.w
    history = w.experience(seed, k)
    R, F, law, port = w.world(seed, k)
    result, ref, n = check(seed, R, port)
    full, short, _ = b.monitor(seed, R, port)
    S, other = w.tables(R, F, history, result)
    for name, key in {
        "reference": ref,
        "complete": full,
        "sequential": short[0],
    }.items():
        other[name] = w.tables(R, F, history, key)[0]
    other["weak"] = (R + other["reference"]) * 0.5
    return (S, law, other), {
        "probe": [
            96,
            2 * n,
            int(result is None),
            int(result is not None and result[1]),
        ],
        "decisions": [
            2 * short[1],
            int(result == ref and ref is not None),
            int(result != ref and result is not None),
            int(ref is None),
        ],
    }


def trial(seed, k, trained, n=256):
    return b.w.run(seed, k, trained, n, prepare)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
