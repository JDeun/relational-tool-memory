"""R7386. Rebuild the likelihoods and attainable accuracies from integer paths."""

import numpy as np
import rtm_repair_forwardguard_score as s
from rtm_repair_forwardguard_counts import recount
from rtm_repair_reproduce import compare

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7386, "verify")


def audit(index, truth, raw, threshold, passed):
    y = recount(index, truth, raw, threshold)
    x = y["groups"]
    d = np.stack([x[..., 5] - x[..., i] for i in (2, 3, 7, 0)], -1)
    avg = d.mean(2).mean(1)
    worst = d.mean(2).min(1)
    robust = (
        np.stack([np.delete(d, g, axis=2).mean((1, 2)) for g in range(8)]).min(0)
        > 1e-12
    )
    ok = (avg >= np.array([0.01, 0.01, 0.01, 0.03]) - 1e-12) & robust & passed[:, None]
    return {
        **y,
        "avg": avg,
        "worst": worst,
        "stress": x[:, -1, :, 5].mean(1) - x[:, -1, :, 1].mean(1),
        "trust": ok[:, :2] & (worst[:, :2] >= -0.01 - 1e-12),
        "internal": ok[:, 2:],
    }


def check_bound(y):
    x = y["groups"].mean(2)
    if np.max(x - y["known"][None, :, None]) > 1e-12:
        raise ValueError("Exceeded known-environment ceiling")
    if np.max(x.mean(1)) > y["bound"].mean() + 1e-12:
        raise ValueError("Exceeded shared-environment ceiling")
    np.testing.assert_allclose(
        x[:, :, 6], np.tile(y["bound"], (2, 1)), rtol=0, atol=1e-12
    )
    if np.max(x[:, :, :4].mean(1)) > y["solo"] + 1e-12:
        raise ValueError("Exceeded solo ceiling")


def report():
    d, r, _, trained = p.inputs()
    y = audit(d["index"], d["truth"], r["raw"], trained["threshold"][15], r["passed"])
    check_bound(y)
    f = io.load(p.DEST, PINS[7384])
    np.testing.assert_array_equal(y["allow"], f["allow"])
    compare(io.load(s.DEST, PINS[7385]), y)
    return {
        "run": 7386,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7384, 7385)],
        "layout": "Full branch recount from integer peer paths. Guard, leave-one-out checks, and pooled optima using solitary, peer and known-environment observations.",
    }, {
        "trust": y["trust"],
        "internal": y["internal"],
        "limits": np.array([y["solo"], y["bound"].mean(), y["known"].mean()]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
