"""Equalize the expected error budget on two-name requests."""

import json

import numpy as np
import rtm_repair_memodaydory_glenmeadowkite as b
from rtm_repair_memodaydory_glenmeadowkite import a, d, e, h

SEEDS = range(171901001, 171901005)


def independent(w, i, x, y, coef):
    m, p, q = d.channels(w, coef, True)
    z = (m + y * a.e.take(q, i)) / (1 + y * a.e.take(p, i))
    post = (z + x * w.lam) / (1 + z * x * w.lam)
    return -post * w.u / (1 - w.u)


def calibrate(seed, coef, n=1024):
    data = []
    for k in range(8):
        _, w, i, x, y, pred, _ = h.run(seed + 3000 + 100 * k, k, n, coef)
        joint, _ = b.odds(w, i, x, y, coef)
        basic = independent(w, i, x, y, coef)
        data.append(np.column_stack([joint, basic, 1 - w.u, pred["independent"] < 0]))
    z = np.concatenate(data)
    budget = 0.95 * float(z[:, 2] @ z[:, 3])
    levels = [b.threshold(z[:, [j, 2]], budget) for j in (0, 1)]
    used = [float(z[z[:, j] > v + 1e-10, 2].sum()) for j, v in enumerate(levels)]
    assert max(used) <= budget + 1e-10
    return [*levels, budget, *used]


def trial(seed, k, coef, param, n=2048):
    job, w, i, x, y, p, err = h.run(seed, k, n, coef)
    joint, m = b.odds(w, i, x, y, coef)
    ref, m0 = b.odds(w, i, x, y, coef, True)
    basic = independent(w, i, x, y, coef)
    err = max(err, float(abs(m - m0).max()))

    def decide(v, j):
        return np.where(v > param[j] + 1e-10, -1, 1)

    pred = {name: p[name] for name in ("neither", "recent", "none", "guard")}
    pred.update(
        memory=decide(joint, 0),
        direct=decide(ref, 0),
        independent=decide(basic, 1),
        dynamic=p["memory"],
        plain=p["independent"],
    )
    assert np.array_equal(pred["memory"], pred["direct"]) and err < 2e-12
    return job.score(
        pred,
        err,
        {
            "route": a.counts(i),
            "shift": [
                int((pred[k] != pred[j]).sum())
                for k, j in (("memory", "dynamic"), ("independent", "plain"))
            ],
        },
    )


def batch(seed):
    coef = e.train(seed)[0]
    params = calibrate(seed, coef)
    return [params, [trial(seed + 100 * k, k, coef, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
