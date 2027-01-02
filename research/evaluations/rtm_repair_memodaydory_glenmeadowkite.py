"""Compare hard protection with a held-out expected public error budget."""

import json

import numpy as np
import rtm_repair_memodaydory_ridgewaterlark as h
from rtm_repair_memodaydory_ridgewaterlark import a, d, e

SEEDS = range(170301001, 170301005)


def odds(w, act, x, y, coef, expand=False):
    m, p, q = e.expanded(w, coef) if expand else d.channels(w, coef)
    a0 = 1 + y * a.e.take(p, act)
    b = m + y * a.e.take(q, act)
    assert (a0 > 0).all()
    if expand:
        pos = (a0 + b) * (1 + x * w.lam)
        neg = (a0 - b) * (1 - x * w.lam)
        m = (pos - neg) / (pos + neg)
    else:
        m = (b + w.lam * x * a0) / (a0 + w.lam * x * b)
    return -m * w.u / (1 - w.u), m


def threshold(z, budget):
    order = (-z[:, 0]).argsort()
    cost = z[order, 1].cumsum()
    k = int((cost <= budget).sum())
    return max(1.0, float(z[order[k], 0])) if k < len(z) else 1.0


def calibrate(seed, coef, n=1024):
    data = []
    for k in range(8):
        _, w, i, x, y, pred, _ = h.run(seed + 3000 + 100 * k, k, n, coef)
        r, _ = odds(w, i, x, y, coef)
        data.append(np.column_stack([r, 1 - w.u, pred["independent"] < 0]))
    z = np.concatenate(data)
    budget = 0.95 * float(z[:, 1] @ z[:, 2])
    level = threshold(z, budget)
    used = float(z[z[:, 0] > level + 1e-10, 1].sum())
    assert used <= budget + 1e-10
    return level, [budget, used]


def trial(seed, k, coef, level, n=2048):
    job, w, i, x, y, pred, err = h.run(seed, k, n, coef)
    r, m = odds(w, i, x, y, coef)
    ratio, ref = odds(w, i, x, y, coef, True)
    err = max(err, float(abs(m - ref).max()))
    dynamic = pred["memory"]
    pred = {
        key: pred[key] for key in ("recent", "none", "guard", "independent", "neither")
    }
    pred.update(
        memory=np.where(r > level + 1e-10, -1, 1),
        direct=np.where(ratio > level + 1e-10, -1, 1),
        dynamic=dynamic,
    )
    src = pred["independent"]
    dst = pred["memory"]
    return job.score(
        pred,
        err,
        {
            "route": a.counts(i),
            "swap": [
                int((src > dst).sum()),
                int((src < dst).sum()),
                int((dynamic != dst).sum()),
            ],
        },
    )


def batch(seed):
    coef = e.train(seed)[0]
    level, stat = calibrate(seed, coef)
    return [[level, *stat], [trial(seed + 100 * k, k, coef, level) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
