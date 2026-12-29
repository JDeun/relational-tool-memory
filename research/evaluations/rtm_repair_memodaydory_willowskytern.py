"""Replicate the original cyclic corruption with a frozen public mask on new data."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_olivebrooktern as c
from rtm_repair_memodaydory_firbanklark import a, calib, d, history

SEEDS = range(205101001, 205101005)


def cyclic(seed, k):
    R, F, clean = history(seed, k)
    bad = clean.copy()
    bad[::3] = (bad[::3] + 1) % R.shape[-1]
    ids = np.flatnonzero((bad != clean).ravel())
    return R, F, bad, clean, ids


def trial(seed, k, trained, n=256):
    report = a.c.b.a.report

    def score(target, group, pred, **kw):
        row = report(target, group, pred, **kw)
        old = calib.paired(target, group, pred, "guardref", "frozen")
        now = calib.paired(target, group, pred, "protected", "frozen")
        impact = calib.paired(target, group, pred, "protected", "guardref")
        for i in (0, 2, 4):
            assert (
                now[i] - now[i + 1] == old[i] - old[i + 1] + impact[i] - impact[i + 1]
            )
        row["info"]["ordinary"] = old
        wrong = group == 0
        prior = pred["frozen"] == target
        lost = (pred["guardref"] != target) & prior & wrong
        assert not np.any(lost & (pred["protected"] != target))
        assert old[3] == int(lost.sum()) and now[3] == 0
        return row

    with (
        patch.object(c, "incident", cyclic),
        patch.object(c.v, "changes", c.changes),
        patch.object(a.c.b.a, "report", score),
    ):
        return c.v.study_one(seed, k, trained, n)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
