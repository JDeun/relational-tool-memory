"""Learn a posterior over keeping the past lifetime or adapting to recent unlabeled traffic."""

import json

import numpy as np
import rtm_repair_memodaydory_honeycoastchat as i
from rtm_repair_memodaydory_honeycoastchat import a, b, h, r

SEEDS = range(163901001, 163901005)


def adapt(old, v):
    grid = np.r_[old, np.linspace(0, 1, 33)]
    terms = 1 - grid[:, None] + grid[:, None] * v
    with np.errstate(divide="ignore"):
        score = np.log(terms).sum(1)
    score[0] += np.log(33.0)
    w = np.exp(score - score.max())
    w /= w.sum()
    return float(w @ grid), float(w[0])


def trial(seed, k, model, tables, n=2048):
    size = (6, 8)[k % 2]
    table, err = tables[size]
    base, recent, actual = [
        (1.0, 1.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 1.0),
        (1.0, 1.0, 0.0),
    ][k // 2]
    pi = r.fit(seed, size, r.POS, model[2].kernel)["memory"]
    x = i.past(seed + 40000, 512, size, model, table, pi, base, False)
    y = i.past(seed + 42000, 32, size, model, table, pi, recent, False)
    old = i.mle(x)
    rate, z = adapt(old, y)
    rates = {"memory": rate, "old": old, "recent": i.mle(y), "pool": i.mle(np.r_[x, y])}
    return i.evaluate(
        seed,
        n,
        size,
        model,
        table,
        pi,
        actual,
        rates,
        [rate, z, old, rates["recent"], rates["pool"]],
        err,
    )


def batch(seed):
    model = b.fit(seed)
    tables = {n: h.triples(model[2].kernel, n) for n in (6, 8)}
    return [0, [trial(seed + 100 * k, k, model, tables) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
