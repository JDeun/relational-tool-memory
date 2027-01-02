"""R7358. Primary held-out replication and prespecified partial-match control."""

import numpy as np
import rtm_repair_rulefresh_policy as p
import rtm_repair_ruleonce_score as once

io, PINS, src = p.io, p.PINS, p.src
LOCK = "69c68287902b2d23f8e245311c60653cdb8b926dbf4453fa6a6c3cc9ab89661f"
COMMIT = "e5a475629a8cdd4667bc4550c62a93152e921a68"
DEST = src.file(7358, "score")
EPS = 1e-12


def compare_partial(g, passed):
    exact = g[0, ..., 4, 3]
    soft = g[1, ..., 4, 3]
    rotated = g[1, ..., 4, 4]
    delta = soft[..., None] - np.stack([exact, rotated], -1)
    outside = delta[:, :, 6:, :].mean(1)
    accept = (
        (outside.mean(1) >= 0.03 - EPS)
        & (outside.min(1) > EPS)
        & (delta.mean((1, 2)) >= 0.01 - EPS)
        & (delta.mean(2).min(1) >= -0.01 - EPS)
        & passed[:, None]
    )
    return {"partialDelta": delta, "partial": accept}


def evaluate(index, f):
    x = once.prev.integrate(f)
    modes = []
    for raw in f["raw"]:
        g = once.prev.grade(index, {"raw": raw, "passed": f["passed"]}, x)["groups"]
        modes.append({"groups": g, **once.summarize(g, f["passed"])})
    results = {k: np.stack([m[k] for m in modes]) for k in modes[0]}
    return {**x, **results, **compare_partial(results["groups"], f["passed"])}


def inputs():
    if LOCK != PINS[7357]:
        raise ValueError("Changed choices")
    return io.load(src.DEST, PINS[7354])["index"], io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7358,
        "registration": p.REG,
        "sources": [PINS[7354], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R7352 outputs with leading exact and partial mode. Trust[0] is primary. Partial compares limited correction on partial vs exact and rotated. PartialDelta by model, environment, group and reference.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
