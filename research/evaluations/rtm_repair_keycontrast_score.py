"""R7397. Paired key residuals and language transfer with item-level controls."""

import numpy as np
import rtm_repair_keycontrast_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "e0b349d0d7b5f77dee1e45edf833a0449ac95f5688fc632c2a24cd5da19e3b88"
COMMIT = "bf4eebf036a0e95db0b622b9109893b91f7c449b"
DEST = p.file(7397, "score")
EPS = 1e-12


def gates(g):
    d = g[..., 5:6] - g[..., [3, 2, 6]]
    mean = d.mean((1, 2))
    keep = (32 * mean[:, None] - d.mean(2)) / 31
    passed = (mean >= np.array([0.05, 0.01, 0.01]) - EPS) & (keep.min(1) > EPS)
    used = passed[:, 0] & (g[..., 5].mean(1).min(1) > 0.5 + EPS)
    return {
        "gaps": mean,
        "used": used,
        "internal": used & passed[:, 1:].all(1),
        "transfer": g[..., 8].mean(1) >= 0.55 - EPS,
    }


def evaluate(route, f):
    target = (1 - 2 * route[64::2, 2])[:, None] * np.array([1, -1])
    signed = f["votes"] * target[None, :, :, None]
    groups = (0.5 + 0.5 * signed).reshape(2, 32, 2, 2, 2, 9).mean((3, 4))
    null = (0.5 + 0.5 * f["null"] * target[None, :, :1]).mean(1)
    branches = (signed[:, :, 0][:, :, [2, 5], None] == np.arange(-1, 2)).sum(1)
    return {
        "groups": groups,
        "null": null,
        "directions": branches,
        "atLeast": (null >= null[:, :1] - EPS).sum(1),
        **gates(groups),
    }


def inputs():
    if LOCK != PINS[7396]:
        raise ValueError("Changed contrasts")
    return io.load(src.DEST, PINS[7390])["route"], io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7397,
        "registration": p.REG,
        "sources": [PINS[7390], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Clean object pairs by model, pair, language, method. Counts of key contrasts wrong, tied, right per 128 events. Null per model and calibration reversal, counted at least original.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
