"""Integrate the persistent identity of the miscalibrated sensor."""

import json

import numpy as np
import rtm_repair_memodaydory_darkibis as k

SEEDS = range(92701001, 92701041)
PRIOR = np.array([0.5] + [0.05] * 6 + [0.2])


def fit(sys, bank, order):
    w, P, q, upper, tab = sys
    n = len(order)
    y = bank[np.arange(n), order]
    a = q[:, order, y]
    b = q[:, order, np.array([0, 2, 1, 3])[y]]
    flip = np.where(np.arange(6)[:, None, None] == order, b[None], a[None])
    miss = np.where(np.arange(n) < 5, a, 0.60 * a + 0.40 * (y == 0))
    likes = np.concatenate((a[None], flip, miss[None]), 0).prod(2)

    def item(z):
        post = k.h.unit(w * z)
        u = post @ P
        return 2 * n, u, float(post @ upper - abs(u @ tab).sum())

    return item(likes[0]), item(PRIOR @ likes)


def plans(sys, bank):
    q = sys[2]
    rank = np.argsort(-np.abs(q[0, :, 2] - q[0, :, 1]), kind="stable")
    choices = {}
    for name, ids in {
        "contrast": np.full(11, rank[0]),
        "spread": rank[np.arange(11) % 3],
        "cycle": np.arange(11) % 6,
        "cycle_full": np.arange(24) % 6,
    }.items():
        nominal, robust = fit(sys, bank, ids)
        choices[name] = nominal
        choices["robust_" + name] = robust
    choices["decision_bound"] = choices["robust_spread"]
    return choices


def study(seeds=SEEDS):
    rows = [k.trial(seed, plans) for seed in seeds]
    ix = np.random.default_rng(seeds[0] + 40000).integers(
        len(seeds), size=(20000, len(seeds))
    )
    groups = {str(j): [i for i in range(8) if i != j] for j in range(8)}
    groups.update(
        all=range(8),
        known=range(6),
        flat=(2, 5),
        fault=(3, 4),
        block=(6, 7),
        normal=(0, 1),
    )
    tests = {
        ref: {key: k.l.test.test(rows, ix, g, ref) for key, g in groups.items()}
        for ref in (
            "cycle_full",
            "fixed_cycle_full",
            "robust_cycle_full",
            "fixed_robust_cycle_full",
        )
    }
    return {"tests": tests, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
