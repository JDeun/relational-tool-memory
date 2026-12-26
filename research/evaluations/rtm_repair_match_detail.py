"""R6211. Matched costs and a symmetric split into reading and inspection effects."""

import numpy as np
import rtm_repair_match_path as path

plan = path.plan
io = plan.io
PINS = plan.PINS
DEST = plan.plan.base.data.file(6211, "match-detail")


def split(c, b):
    j = plan.SOURCES.index(b)
    aa, ab, ba, bb = c[..., 0, 0], c[..., 0, b], c[..., j, 0], c[..., j, b]
    read = ((ab - aa) + (bb - ba)) / 2
    inspect = ((ba - aa) + (bb - ab)) / 2
    np.testing.assert_allclose(read + inspect, bb - aa, rtol=0, atol=1e-12)
    return np.stack([read, inspect, bb - aa], -1)


def compare(avg):
    failure, buy, unpaid = np.moveaxis(avg, -1, 0)
    cost = failure + 0.04 * buy
    coverage = 1 - buy
    if not (coverage > 0).all():
        raise ValueError("No unassisted decisions")
    success = 1 - unpaid / coverage
    gain = cost[..., 3:8].min(-1) - cost[..., 0]
    bare = cost[..., 8] - cost[..., 0]
    return {
        "cost": cost,
        "unaided": success,
        "advantage": gain,
        "memory": bare,
        "useful": bare >= 0.03 - 1e-12,
        "distinct": gain >= 0.005 - 1e-12,
        "split": np.stack([split(cost, b) for b in (1, 4)], -2),
    }


def report():
    z = io.load(path.DEST, PINS[6210])
    y = np.stack([z[pre + "_metrics"] for pre in plan.plan.COHORTS], axis=1)
    grouped = y.reshape(3, 3, 2, 2, 128, 2, 2, 5, 9, 3).mean((2, 4))
    avg = np.concatenate((grouped, grouped.mean(1, keepdims=True)), 1)
    return {
        "run": 6211,
        "registration": plan.REG,
        "sources": [PINS[6210]],
        "layout": "Timing, environment (stable, switch, return, equal mixture), cohort, seed, model, inspector, reader. Mean has R6209 metrics. Split replaces inspector and reader by comparator (linear or logistic) then read, inspection path and total savings relative to that comparator. Positive favors damped.",
    }, {"mean": avg, **compare(avg)}


if __name__ == "__main__":
    io.save(DEST, *report())
