"""R7377. Validate eight-slot inclusion with a total-count calculation."""

import numpy as np
import rtm_repair_forwardhalf_score as s
from rtm_repair_forwardhalf_counts import counts
from rtm_repair_reproduce import compare

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = p.file(7377, "verify")
EPS = 1e-12


def assess(index, truth, raw, passed):
    c = counts(index, truth, raw)
    g = c["groups"]
    chosen = g[..., 0, 0]
    diffs = np.stack(
        [
            chosen - baseline
            for baseline in (
                g[..., 1, 0],
                g[..., 2, 0],
                g[..., 0, 1],
                g[..., 0, 2],
                c["off"],
            )
        ],
        axis=-1,
    )
    worst = diffs.mean(2).min(1)
    mean = diffs.mean((1, 2))
    leave = np.stack([np.delete(diffs, i, axis=2).mean((1, 2)) for i in range(8)])
    ok = (
        (leave.min(0) > EPS)
        & (mean >= np.array([0.01] * 4 + [0.03]) - EPS)
        & passed[:, None]
    )
    return {
        **c,
        "average": mean,
        "worst": worst,
        "priority": ok[:, :2] & (worst[:, :2] >= -0.01 - EPS),
        "internal": ok[:, 2:],
        "versusFull": chosen.mean((1, 2)) - c["full"].mean((1, 2)),
    }


def inspect(y):
    bound = y["ceiling"]
    gap = bound[None, :, :, None] - y["groups"].mean(2)
    if gap.min() < -EPS:
        raise ValueError("Exceeds information bound")
    np.testing.assert_allclose(np.diff(bound[:3], axis=1), 0, rtol=0, atol=EPS)
    np.testing.assert_allclose(y["off"], 0.5, rtol=0, atol=EPS)
    return gap


def report():
    d, f = p.inputs()
    y = assess(d["index"], d["truth"], f["raw"], f["passed"])
    compare(io.load(s.DEST, PINS[7376]), y)
    return {
        "run": 7377,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7375, 7376)],
        "layout": "Compute expected allocation from all 16 histories, verify ceiling and disabled memory, compare every group, omission gate and budget result.",
    }, {"headroom": inspect(y), "priority": y["priority"], "internal": y["internal"]}


if __name__ == "__main__":
    io.save(DEST, *report())
