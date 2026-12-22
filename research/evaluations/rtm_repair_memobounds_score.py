"""R7457. The extrema of a bilinear response mixture occur at the corners."""

import numpy as np
import rtm_repair_memobounds_policy as p

io, PINS = p.io, p.PINS
LOCK = "e683de47bb59cf8cb8a691b1802443ae2d8a67a1689752d28c603355dbedb860"
COMMIT = "d7072f0e46f657cb0f566073b42ce941d7bc8da3"
DEST = p.file(7457, "score")


def limits(gain):
    # Last no-harm point connected to e=0. A negative starting gain has no guarantee.
    first, last = gain
    slope = first - last
    ratio = np.divide(first, slope, where=slope > 1e-12, out=np.ones_like(first))
    return np.where(first < -1e-12, -1.0, ratio.clip(0, 1))


def evaluate(u):
    if not np.array_equal(
        u["mix"], [[0.0, 0.0], [0.2, 0.0], [0.0, 0.5], [0.2, 0.5], [0.1, 0.0]]
    ):
        raise ValueError("Changed mixture points")
    vertices = u["endpoint"]
    if vertices.shape != (3, 9, 8, 2, 2, 4) or not np.isfinite(vertices).all():
        raise ValueError("Expected three conditional response tables")
    err, copy = u["mix"].T
    weights = np.stack([(1 - err) * (1 - copy), err * (1 - copy), copy], axis=1)
    rate = np.einsum("rv,vegmkc->regmkc", weights, vertices)
    gain = rate[:4, ..., :1] - rate[:4, ..., 1:]
    mean = gain.mean((1, 2)).min(0)
    worst = gain.mean(2).min((0, 1))
    group = gain.mean(1)
    omit = ((group.sum(1, keepdims=True) - group) / 7).min((0, 1))
    vs_keep = (vertices[:2, ..., 0] - vertices[:2, ..., 3]).mean(2)
    bound = np.stack([limits(vs_keep).min(0), limits(vs_keep.mean(1))], axis=-1)
    valid = (
        u["passed"][:, None, None]
        & (mean >= 0.01 - 1e-12)
        & (worst >= -0.01 - 1e-12)
        & (omit > 1e-12)
    )
    return {
        "rate": rate,
        "mean": mean,
        "worst": worst,
        "omit": omit,
        "bound": bound,
        "valid": valid,
    }


def report():
    if LOCK != PINS[7456]:
        raise ValueError("Modified recheck mechanisms")
    return {
        "run": 7457,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Four corners then 10% independent error. Minimum mean, environment and leave-one gains across the rectangle. No-copy error limits versus keep for every environment and for average. -1 excludes the origin.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
