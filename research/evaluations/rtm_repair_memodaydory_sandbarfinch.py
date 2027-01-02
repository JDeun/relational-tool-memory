"""Fold the ten public contexts into three absolute gap cases."""

import json

import numpy as np
import rtm_repair_memodaydory_stonepeakmerlin as b
from rtm_repair_memodaydory_stonepeakmerlin import c, h, j

SEEDS = range(178901001, 178901005)


def compile_table(op):
    k = (op.kernel + op.kernel.T) * 0.5
    assert k.shape == (3, 3) and abs(k.sum() - 1) < 1e-13
    return np.asarray([k[2, 0], k[0, 1], k[2, 1], k[1, 1], max(k[0, 0], k[2, 2])])


def value(up, down, u, data):
    a, b0, e, z, peak = data
    d = 1 - 2 * (a + b0 + e)
    general = (1 - u) * (up + down)
    left = u * up
    right = u * down
    hi = np.maximum(left, right)
    zero = np.maximum(general * d + z * (left + right), peak * hi)

    def wing(x, y):
        one = np.maximum(general * (a + b0) + b0 * y, np.maximum(b0 * x, a * hi))
        two = e * np.maximum(general + y, x)
        return one + two

    return zero + wing(left, right) + wing(right, left)


def score(rows, u, data):
    return 0.5 * sum(value(x, y, u, data) for x, y in j.v.branches(rows))


def policy(data, boost=0.0, kind="memory"):
    def choose(w, u, history, model, coef):
        return b.pick(score(h.channel(w, coef, kind), u / (1 + boost * (1 - u)), data))

    return choose


def batch(seed):
    trained = c.fit(seed)
    table = compile_table(trained[1][2])
    return [
        table.tolist(),
        [b.trial(seed + 100 * k, k, trained, table, score) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
