"""R8732. Independently reconstruct choices, FIFO times, energy and byte gates."""

import numpy as np
import rtm_repair_memodaybytes_data as data
import rtm_repair_memodaydefer_data as prior
from rtm_repair_memodaybytes_check import verify_trace
from rtm_repair_memodaybytes_stats import recount
from rtm_repair_memodaydefer_check import verify_calls
from rtm_repair_memodaydefer_reference import verify_reference


def audit(raw, report, i, v):
    eq = np.testing.assert_array_equal
    for k, x in v.items():
        np.testing.assert_allclose(report[k][i], x, atol=1e-10, rtol=1e-12)
    for k in (
        "setupS",
        "rssStart",
        "rssEnd",
        "pssStart",
        "pssEnd",
        "rssPeak",
        "energyJ",
        "durationS",
    ):
        eq(raw[k], report[k][i])
    for k in ("incBytes", "allocated", "reserved"):
        eq(np.max(raw[k], axis=2), report[k][i])
        eq(raw[k][4], 0)
    for k in ("misses", "evictions", "used", "peak"):
        eq(raw[k][:, :, -1], report[k][i])
    assert (raw["spanNs"] > 0).all()
    eq(raw["durationS"], raw["spanNs"] / 1e9)
    assert (v["wallMs"] <= raw["durationS"] * 1e3).all()
    assert (raw["incBytes"] <= raw["allocated"]).all()
    assert (raw["allocated"] <= raw["reserved"]).all()
    eq(raw["mJ"][4], -1)
    start, stop = np.moveaxis(raw["mJ"], 2, 0)
    eq(
        raw["energyJ"],
        np.where((start >= 0) & (start < stop), (stop - start) / 1000, -1.0),
    )
    valid = np.empty((5, 2), bool)
    for m in range(5):
        for b in range(2):
            valid[m, b] = (
                sum(v["mismatch"][m, b]) == 0 and int(v["restored"][m, b]) == 256
            )
    eq(report["valid"][i], valid)
    small, large = v["wallMs"][:2].T
    good = all(valid[:2].flat) and raw["misses"][0, 0, -1] > raw["misses"][1, 0, -1]
    good = good and small[1] / small[0] <= 0.8 and large[1] / large[0] <= 1.1
    good = good and v["batchMs"][1, 0, 1] <= v["batchMs"][0, 0, 1]
    eq(report["compression"][i], good)
    for m in (2, 3, 4):
        for b in range(2):
            win = (
                valid[1, b]
                and valid[m, b]
                and v["batchMs"][1, b, 1] <= v["batchMs"][m, b, 1]
            )
            win = win and v["correctPerSecond"][1, b] > v["correctPerSecond"][m, b]
            win = win and all(v[k][1, b] >= v[k][m, b] for k in ("hits", "within500"))
            eq(report["against"][i, m - 2, b], win)


def report():
    public, ep, lock, score = map(data.read, (8726, 8727, 8730, 8731))
    signs = verify_calls(public, ep, prior.read(8721))
    expected, target = verify_reference(public, ep, signs)
    eq = np.testing.assert_array_equal
    eq(score["target"], target)
    eq(lock["expected"], expected[:, [0, 0, 0, 2, 3]])
    for i, model in enumerate(data.MODELS):
        raw = data.read(8728 + i)
        verify_trace(public, ep, raw, model)
        eq(raw["pred"].reshape(5, 2, 4, 256), lock["responses"][i])
        audit(raw, score, i, recount(raw, lock["expected"][i], target))
    return {
        "run": 8732,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (*range(8702, 8707), 8721, *range(8726, 8732))
        ],
        "layout": "Independent status and day reconstruction, LRU replay, energy, queue, correction and screening gates.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "valid": score["valid"].all(axis=(0, 2)),
        "compression": np.asarray(score["compression"].all()),
        "against": score["against"].all(axis=(0, 2)),
    }


if __name__ == "__main__":
    data.io.save(data.file(8732, "verify"), *report())
