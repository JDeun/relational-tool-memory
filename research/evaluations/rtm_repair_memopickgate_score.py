"""R7850. Pair probes within ambiguous histories and test gate and accuracy changes."""

import numpy as np
import rtm_repair_memopickgate_policy as p
from rtm_repair_memoretrust_score import adjusted

src, io, PINS = p.src, p.io, p.PINS
LOCK = "6120bfa0b52fa6a74748bea85cc7735b040123e4bc0c6566d089c6d541949b28"
COMMIT = "a8186e2d12427ce78f241e29bb81f8e156d1ad6f"
DEST = p.file(7850, "score")


def evaluate(d, z, x):
    mask = np.arange(64) % 4 < 2
    distinguish = d["runs"][mask, 1:3, 1] != d["runs"][mask, 1:3, 2]
    np.testing.assert_array_equal(distinguish.sum(1), 1)
    idx = distinguish.astype(int).argsort(axis=1)

    def collect(r):
        return (
            np.take_along_axis(r[:, mask], idx[None, ..., None], axis=2)
            .reshape(2, 16, 2, 2, -1)
            .mean(2)
        )

    allv = np.concatenate([z["vote"], x["extra"]], -1)
    g = collect(
        np.mean([(1 + (1 - 2 * t) * allv[:, :, :, t, t]) / 2 for t in range(2)], 0)
    )
    w = collect(np.mean([x["gate"][:, :, :, t, t] for t in range(2)], 0))
    np.testing.assert_allclose(g[:, :, 0], 0.5, rtol=0, atol=1e-12)
    delta = (w[:, :, 1, :2] - w[:, :, 0, :2]) * [-1, 1]
    diff = g[:, :, 1, :1] - g[:, :, 1, 6:8]
    a, b = adjusted(delta), adjusted(diff)
    moved = (a <= 0.05).all(1) & (delta.mean(1) >= 0.05).all(1)
    keep = (b <= 0.05).all(1) & (diff.mean(1) >= 0.02).all(1)
    return {
        "weights": w,
        "groups": g,
        "summary": g.mean(1),
        "weightMean": w.mean(1),
        "shift": delta.mean(1),
        "gain": diff.mean(1),
        "shiftAdjusted": a,
        "adjusted": b,
        "moved": moved,
        "keep": keep,
    }


def report():
    if PINS[7849] != LOCK:
        raise ValueError("Changed gate")
    return {
        "run": 7850,
        "registration": p.REG,
        "sources": [PINS[7840], PINS[7843], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, probe discrimination (no/yes), method or weight. Shift is old decrease then check increase.",
    }, evaluate(
        io.load(src.DEST, PINS[7840]),
        io.load(src.file(7843, "policy"), PINS[7843]),
        io.load(p.DEST, LOCK),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
