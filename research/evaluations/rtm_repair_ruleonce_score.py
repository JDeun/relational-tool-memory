"""R7352. Test bounded correction and compare equally informed single-use outputs."""

import numpy as np
import rtm_repair_ruleonce_policy as p
import rtm_repair_ruletrust_score as prev

io, PINS = p.io, p.PINS
LOCK = "4b9a52c7923056d36327a06abdce9e78b808913bcf0258b5477b04390a8f64b3"
COMMIT = "9170125ccf0d23d80e749fcd62a37bea00852cd3"
DEST = p.file(7352, "score")
EPS = 1e-12


def summarize(groups, passed):
    diff = groups[..., 4, 3, None] - groups[..., [1, 3], 3]
    mean = diff.mean(1)
    trust = (
        (mean.mean(1) >= 0.01 - EPS)
        & (((mean.sum(1, keepdims=True) - mean) / 7).min(1) > EPS)
        & (diff.mean(2).min(1) >= -0.01 - EPS)
        & passed[:, None]
    )
    gaps, checks = [], []
    for method in [0, 4]:
        g = groups[..., method, :].copy()
        g[..., 5] = g[..., 3]
        report = prev.base.summarize(g, passed)
        gaps.append(report["gaps"])
        checks.append(report["internal"])
    return {"trust": trust, "gaps": np.stack(gaps), "internal": np.stack(checks)}


def inputs():
    if LOCK != PINS[7351]:
        raise ValueError("Changed policy")
    return (
        p.trust.inputs()["index"],
        io.load(p.trust.DEST, PINS[7348]),
        io.load(p.DEST, LOCK),
    )


def report():
    idx, old, f = inputs()
    x = prev.integrate({**old, "state": f["state"]})
    groups = prev.grade(idx, f, x)["groups"]
    return {
        "run": 7352,
        "registration": p.REG,
        "sources": [PINS[7339], PINS[7348], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Axes as R7349 with a fifth correction policy and method 3 corresponding to a single use. Gaps and internal gates compare policies 0 and 4 to their respective controls.",
    }, {**x, "groups": groups, **summarize(groups, f["passed"])}


if __name__ == "__main__":
    io.save(DEST, *report())
