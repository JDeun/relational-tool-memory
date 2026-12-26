"""R7445. Measure gains and harm of paired fallback decisions."""

import numpy as np
import rtm_repair_memofallback_policy as p
from rtm_repair_keycluster_score import holm, tail

io, PINS = p.io, p.PINS
LOCK = "632848a731b4a0df9724f240d05cf69c172e989096e64ec5915da87c1f9f6271"
COMMIT = "88fd8a414ce152c748ae806f248474d5f3c3c28e"
DEST = p.file(7445, "score")


def evaluate(z):
    v = z["vote"]
    if v.shape != (2, 32, 2, 2, 7) or z["use"].shape != v.shape[:-1]:
        raise ValueError("Unexpected decision grid")
    points = 1 + v * np.array([[1], [-1]])
    score = points.sum((2, 3))
    lang = points.mean((1, 3)) / 2
    diff = score[..., :1] - score[..., 1:]
    omitted = (diff.sum(1, keepdims=True) - diff) / (31 * 8)
    exceed = np.apply_along_axis(tail, 1, diff)
    adjusted = holm(exceed / 2**32)
    valid = (
        z["passed"][:, None]
        & (adjusted <= 0.05)
        & (omitted.min(1) > 0)
        & (diff.mean(1) / 8 >= z["threshold"] - 1e-12)
        & (lang[..., :1] > lang[..., 1:]).all(1)
    )
    gain = points - points[..., 1:2]
    fixed = np.maximum(gain, 0).sum((1, 2, 3))
    lost = np.maximum(-gain, 0).sum((1, 2, 3))
    calls = 2 * z["use"].sum((1, 2, 3))[:, None] * np.array([1, 0, 1, 1, 1, 1, 1])
    return {
        "score": score,
        "lang": lang,
        "diff": diff,
        "omitted": omitted,
        "exceed": exceed,
        "adjusted": adjusted,
        "valid": valid,
        "fixed": fixed,
        "lost": lost,
        "calls": calls,
    }


def report():
    if PINS[7444] != LOCK:
        raise ValueError("Changed fallback choices")
    return {
        "run": 7445,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [LOCK],
        "layout": "Paired half-points per pair, comparisons against six routes. Fixed and lost are half-points per decision compared to direct similarity. Calls count query forwards only, excluding offline record construction.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
