"""R8662. Join shuffled observations to the hidden intervention schedule."""

import numpy as np
import rtm_repair_memodaystatus_data as data
from rtm_repair_memodaystatus_cost import summarize
from rtm_repair_memodaystatus_extra import SEED
from rtm_repair_memodaystatus_grade import grade
from rtm_repair_memodaystatus_sql import generate


def targets(dates, status):
    rule = np.arange(256) % 4
    feature = np.moveaxis(status[..., rule // 2], -1, 0)
    keep = feature == rule[:, None, None] % 2
    return np.where(keep, dates[:, 0, None], dates[:, 1, None])


def criteria(out):
    lower = out["interval"][..., 0]
    better = (out["delta"] >= 0.02) & (lower > 0)
    gain = better[:, :2, 7].all(1) & (lower[:, 2, 7] > -0.02)
    unique = better[:, :, :6].all((1, 2))
    elapsed, cps = out["cost_wallMs"], out["cost_correctPerSecond"]
    fast = (
        (lower[:, :, 0] > -0.02).all(1)
        & (elapsed[:, 0] <= 0.95 * elapsed[:, 2])
        & (cps[:, 0] * 0.95 >= cps[:, 2])
        & (cps[:, 0] > 0)
    )
    return {"better": better, "currentBenefit": gain, "unique": unique, "faster": fast}


def evaluate(config, first, seed):
    ep, lock = config.read(first + 1), config.read(first + 4)
    public, hidden = generate(seed, 32)
    for k, v in public.items():
        np.testing.assert_array_equal(ep[k], v)
    state = hidden["status"]
    target = targets(ep["dates"], state)
    perm = config.permutation()
    ordered = lock["prediction"][:, :, :, perm.argsort()]
    out = grade(ordered, target, state)
    switched = hidden["oldChannel"] != hidden["newChannel"]
    out["split"] = np.stack(
        [
            (ordered[:, :, :, :, mask] == target[:, mask]).mean(axis=(1, 3, 4, 5))
            for mask in (~switched, switched)
        ],
        axis=1,
    )
    out["changes"] = np.count_nonzero(ordered[:, :, :1] != ordered, axis=(3, 4, 5))
    out["byRule"] = (
        (ordered == target)
        .reshape(2, 3, len(config.ARMS), 64, 4, 32, 4)
        .mean((1, 3, 5, 6))
    )
    costs = [
        summarize(
            config.read(first + 2 + i), lock["prediction"][i, 0, :13], target[perm]
        )
        for i in range(2)
    ]
    out.update({"cost_" + k: np.stack([x[k] for x in costs]) for k in costs[0]})
    out.update(criteria(out))
    return out


def report():
    out = evaluate(data, 8657, SEED)
    return {
        "run": 8662,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8658, 8659, 8660, 8661)],
        "arms": data.ARMS,
        "layout": "Canonical prompt order. Fixed vs swapped mechanisms. Crossed intervals for overall, unequal flags and joint correctness. Timings exclude SQL and encoding.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8662, "score"), *report())
