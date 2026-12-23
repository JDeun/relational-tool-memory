"""R8686. Grade all orders and compare rotating post-encoding measurements."""

import numpy as np
import rtm_repair_memodaysubject_data as data
from rtm_repair_memodaystatus_cost import summarize
from rtm_repair_memodaystatus_score import targets
from rtm_repair_memodaystatus_sql import generate
from rtm_repair_memodaysubject_grade import grade


def evaluate(config, first, seed, grade_fn):
    ep, lock = config.read(first + 1), config.read(first + 4)
    visible, sealed = generate(seed, 32)
    for k, v in visible.items():
        np.testing.assert_array_equal(ep[k], v)
    perm = config.permutation()
    order = perm.argsort()
    pred = lock["prediction"]
    status = sealed["status"]
    target = targets(ep["dates"], status)
    moved = ep["histFlags"][order, :, None, :] != status
    conflict = moved[..., 0] != moved[..., 1]
    out = grade_fn(pred[:, :, :, order], target, conflict)
    cost = []
    for i in range(2):
        raw = config.read(first + 2 + i)
        paired = {
            k.removeprefix("paired_"): v
            for k, v in raw.items()
            if k.startswith("paired_")
        }
        cost.append(summarize(paired, pred[i, 0, :13], target[perm]))
    out.update({"cost_" + k: np.stack([v[k] for v in cost]) for k in cost[0]})
    better = (out["delta"][:, 0] >= 0.02) & (out["interval"][:, 0, :, 0] > 0)
    ok = out["byLanguage"][:, :, 1, 0].min(1) >= 0.60
    changes = np.count_nonzero(pred != pred[:, :, :1], axis=(3, 4, 5))
    unique = better[:, [0, 1, 2, 3, 4, 5, 7, 12, 13, 14, 15]].all(1)
    speed = out["cost_correctPerSecond"]
    p95 = out["cost_batchMs"][..., 1]
    mem = out["cost_incrementMiB"]
    efficient = out["cost_valid"] & (
        (speed[:, :1] > speed[:, 1:3])
        & (p95[:, :1] <= p95[:, 1:3])
        & (mem[:, :1] <= mem[:, 1:3])
    ).all(axis=1)
    return {
        "run": first + 5,
        "registration": config.REG,
        "sources": [config.PINS[n] for n in range(first + 1, first + 5)],
        "arms": config.ARMS,
        "timed": config.PROFILE["paired_timed"],
        "layout": "Canonical order. Overall, conflicting and agreeing changes. Paired prompt family intervals. Accuracy gates pending independent replay and general controls. Timings exclude encoding, indexing setup and SQL.",
    }, {
        **out,
        "target": target,
        "conflict": conflict,
        "changes": changes,
        "better": better,
        "improved": better[:, 6],
        "roleGate": ok,
        "directGate": unique,
        "efficient": efficient,
    }


def report():
    return evaluate(data, 8681, 868102, grade)


if __name__ == "__main__":
    data.io.save(data.file(8686, "score"), *report())
