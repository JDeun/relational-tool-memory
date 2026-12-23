"""R8731. Single-trace screening of compression and reader costs."""

import numpy as np
import rtm_repair_memodaybytes_data as data
import rtm_repair_memodaydefer_data as prior
from rtm_repair_memodaybytes_stats import summarize


def screen(v):
    valid = (v["mismatch"] == 0).all(-1) & (v["restored"] == 256)
    total, p95 = v["wallMs"], v["batchMs"][..., 1]
    cheaper = (
        (v["misses"][1, 0] < v["misses"][0, 0])
        & (total[1, 0] <= 0.8 * total[0, 0])
        & (p95[1, 0] <= p95[0, 0])
        & (total[1, 1] <= 1.1 * total[0, 1])
    )
    against = (
        valid[1]
        & valid[2:]
        & (v["correctPerSecond"][1] > v["correctPerSecond"][2:])
        & (v["hits"][1] >= v["hits"][2:])
        & (v["within500"][1] >= v["within500"][2:])
        & (p95[1] <= p95[2:])
    )
    return {
        "valid": valid,
        "compression": cheaper & valid[:2].all(),
        "against": against,
    }


def collect(raw, expected, target):
    metrics = summarize(raw, expected, target)
    for k in ("misses", "evictions", "used", "peak"):
        metrics[k] = raw[k][..., -1]
    for k in ("incBytes", "allocated", "reserved"):
        metrics[k] = raw[k].max(axis=-1)
    for k in (
        "setupS",
        "durationS",
        "energyJ",
        "rssStart",
        "rssEnd",
        "pssStart",
        "pssEnd",
        "rssPeak",
    ):
        metrics[k] = raw[k]
    return {**metrics, **screen(metrics)}


def report():
    lock = data.read(8730)
    target = prior.read(8724)["target"]
    rows = [collect(data.read(8728 + i), lock["expected"][i], target) for i in range(2)]
    return {
        "run": 8731,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8724, 8728, 8729, 8730)],
        "arms": data.ARMS,
        "limits": data.LIMITS,
        "layout": "GPU J per correct where available. Queue assumes one batch every 100 ms and a 500 ms deadline. Screening on one trace, no replication claim.",
    }, {"target": target, **{k: np.stack([row[k] for row in rows]) for k in rows[0]}}


if __name__ == "__main__":
    data.io.save(data.file(8731, "score"), *report())
