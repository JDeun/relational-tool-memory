"""Cross-check shared budget effects on two-name histories."""

import json

import numpy as np
import rtm_repair_memodaydory_sugarmaplejay as j
from rtm_repair_memodaydory_searidgefinch import cutoff
from rtm_repair_memodaydory_sugarmaplejay import a, b, e, h
from rtm_repair_memodaydory_willowstonejay import SIZES

SEEDS = range(172501001, 172501005)


def data(seed, k, n, coef):
    _, w, i, x, y, p, _ = h.run(seed, k, n, coef)
    return np.column_stack(
        [
            b.odds(w, i, x, y, coef)[0] - 1,
            j.independent(w, i, x, y, coef) - 1,
            1 - w.u,
            p["independent"] < 0,
        ]
    )


def calibrate(seed, coef, sizes=SIZES):
    samples = [data(seed + 3000 + k * 100, k, max(sizes), coef) for k in range(8)]
    result = []
    for n in sizes:
        z = np.concatenate([v[: 2 * n] for v in samples])
        cost = z[:, 2]
        cap = 0.95 * float(cost @ z[:, 3])
        row = [cap]
        for v in z[:, :2].T:
            level = cutoff(v, cost, cap)
            used = float(cost[v > level].sum())
            assert used <= cap + 1e-8
            row.extend([level, used])
        result.append(row)
    return result


def trial(seed, k, coef, params, n=2048):
    task, w, i, x, y, p, err = h.run(seed, k, n, coef)
    r, m = b.odds(w, i, x, y, coef)
    alt, mm = b.odds(w, i, x, y, coef, True)
    err = max(err, float(abs(m - mm).max()))
    other = j.independent(w, i, x, y, coef)
    pred = {key: p[key] for key in ("none", "recent", "neither")}
    pred.update(plain=p["independent"], dynamic=p["memory"])
    for v, (name, ind) in zip(
        params,
        (("small", "small_ind"), ("medium", "medium_ind"), ("memory", "independent")),
    ):
        pred[name] = np.where(r - 1 > v[1], -1, 1)
        pred[ind] = np.where(other - 1 > v[3], -1, 1)
        pred["direct"] = np.where(alt - 1 > v[1], -1, 1)
        assert np.array_equal(pred["direct"], pred[name])
    return task.score(
        pred,
        err,
        {
            "route": a.counts(i),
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
    coef = e.train(seed)[0]
    params = calibrate(seed, coef)
    return [params, [trial(seed + 100 * k, k, coef, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
