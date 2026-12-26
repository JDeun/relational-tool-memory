"""R7513. Test whether adding the two measured effects explains the joint write."""

import numpy as np
import rtm_repair_memojoint_policy as p
from rtm_repair_memobind_score import exact, holm

io, PINS = p.io, p.PINS
LOCK = "f195418c8957d11386e775e6d4d045a80c247e3af37bbeb53057cc5ac7a5843f"
COMMIT = "c5cee4944bae0f9e420186b8e5e657cabcb200bd"
DEST = p.file(7513, "score")


def evaluate(z):
    v, m = z["votes"], z["margin"]
    if (
        v.shape != (2, 32, 2, 2, 2, 2, 6)
        or v.dtype.kind != "i"
        or v.shape != m.shape
        or not np.isfinite(m).all()
        or not np.array_equal(p.choose(m), v)
        or not np.array_equal(z["methods"], p.METHODS)
    ):
        raise ValueError("Unexpected increments")
    points = 1 + v * np.array([1, -1])[:, None]
    axes = (1, 2, 3, 4, 5)
    acc = points.mean(axes) / 2
    lang = points.mean((1, 3, 4, 5)) / 2
    table = points.sum((2, 3, 4, 5)).reshape(2, 2, 16, 6).sum(1)
    diff = table[..., :1] - table[..., 1:4]
    adjusted = holm(np.apply_along_axis(exact, 1, diff) / 65536.0)
    valid = (
        (diff.sum(1) / 1024 >= 0.02)
        & (adjusted <= 0.05)
        & (lang[..., :1] > lang[..., 1:4]).all(1)
    ).all(1)
    different = v[..., 0] != v[..., 1]
    small = (abs(m[..., :2]) <= 1e-4).any(-1)
    opposed = v[..., 2] * v[..., 3] < 0
    count = opposed.sum(axes)
    conditional = (points * opposed[..., None]).sum(axes)
    effect = points[..., 0] - points[..., 1]
    return {
        "accuracy": acc,
        "language": lang,
        "adjusted": adjusted,
        "valid": valid,
        "paired": diff,
        "different": different.sum(axes),
        "small": (different & small).sum(axes),
        "distance": abs(v[..., 0] - v[..., 1]).mean(axes) / 2,
        "better": np.maximum(effect, 0).sum(axes) / 2,
        "worse": np.maximum(-effect, 0).sum(axes) / 2,
        "opposed": count,
        "opposedPoints": conditional / 2,
        "opposedDifferent": (opposed & different).sum(axes),
        "prediction": different.mean(axes) > 0.02,
    }


def report():
    if PINS[7512] != LOCK:
        raise ValueError("Unfrozen effects")
    return {
        "run": 7513,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Joint versus sum, episode and common. Absolute ceiling on switching gain. Opposing-signal points reported without division when there are no opposing signals.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
