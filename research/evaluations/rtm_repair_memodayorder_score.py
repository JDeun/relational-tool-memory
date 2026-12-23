"""R8741. Does the original packing gain survive changes in reuse distance?"""

import numpy as np
import rtm_repair_memodayorder_data as data
from rtm_repair_memodayorder_stats import summarize


def grade(raw, expected, target, visits):
    v = summarize(raw, expected, target, visits)
    for key in ("energyJ", "durationS", "rssPeak", "pssEnd", "setupS"):
        v[key] = raw[key]
    for key in ("incBytes", "allocated", "reserved"):
        v[key] = raw[key].max(-1)
    for key in ("misses", "evictions", "peak"):
        v[key] = raw[key][:, :, -1]
    valid = (v["mismatch"] == 0).all(-1) & (v["restored"] == 256)
    wall = v["wallMs"][1] / v["wallMs"][0]
    joule = v["joulesPerCorrect"][:2]
    ratio = np.divide(
        joule[1], joule[0], out=np.full(3, -1.0), where=(joule > 0).all(0)
    )
    p95 = v["batchMs"][:, :, 1]
    full, packed = v["misses"][:2]
    global_ok = (
        (packed[0] < full[0])
        & (wall[0] <= 0.8)
        & (0 < ratio[0] <= 0.8)
        & (p95[1, 0] <= p95[0, 0])
    )
    stable = (wall[1:] <= 1.10).all() & ((ratio[1:] > 0) & (ratio[1:] <= 1.10)).all()
    win = (
        valid[1]
        & valid[2:]
        & (p95[1] <= p95[2:])
        & (v["hits"][1] >= v["hits"][2:])
        & (v["within500"][1] >= v["within500"][2:])
        & (v["correctPerSecond"][1] > v["correctPerSecond"][2:])
    )
    return {
        **v,
        "valid": valid,
        "timeRatio": wall,
        "jouleRatio": ratio,
        "globalGain": global_ok,
        "stable": stable,
        "compression": global_ok & stable & valid[:2].all(),
        "against": win,
        "pointMatch": (raw["pred"][1] == raw["pred"][2]).sum((1, 2)),
    }


def report():
    public, lock = data.read(8736), data.read(8740)
    target = data.prior.read(8731)["target"]
    result = [
        grade(data.read(8738 + i), lock["expected"][i], target, public["visits"])
        for i in range(2)
    ]
    return {
        "run": 8741,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8731, 8736, 8738, 8739, 8740)],
        "arms": data.ARMS,
        "orders": data.ORDERS,
        "layout": "Model, arm, trace. Queue deadlines simulated after actual arrival-order measurements. Energy -1 means unavailable.",
    }, {
        "target": target,
        "work": lock["work"].sum(3),
        **{k: np.stack([v[k] for v in result]) for k in result[0]},
    }


if __name__ == "__main__":
    data.io.save(data.file(8741, "score"), *report())
