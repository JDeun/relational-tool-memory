"""R8019. Enumerate distribution corners and bisect the safe mixture fraction."""

from math import fsum

import numpy as np
from rtm_repair_apimemo_verify import _check


def _corners():
    # A corner concentrates on one rate, one field, or one cell, leaving
    # the other coordinate uniform when only a marginal can change.
    rate = [tuple((f, q) for f in range(16)) for q in range(4)]
    field = [tuple((f, q) for q in range(4)) for f in range(16)]
    joint = [((f, q),) for f, q in np.ndindex(16, 4)]
    return rate, field, joint


def _radius(corners, threshold):
    # A linear metric is safe for every admissible distribution iff it
    # clears the threshold at each extreme point. Bisect the common interval.
    uniform = fsum(corners) / len(corners)
    if uniform < threshold - 1e-12:
        return 0.0
    if all(v >= threshold - 1e-12 for v in corners):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(64):
        fraction = (lo + hi) / 2
        if all((1 - fraction) * uniform + fraction * v >= threshold for v in corners):
            lo = fraction
        else:
            hi = fraction
    return lo


def _stats(y):
    groups, calls = y["groups"], y["calls"]
    if groups.shape != (2, 16, 4, 8, 6) or calls.shape != (4, 6):
        raise ValueError("Expected two models and six allocation policies")
    internal = groups[:, :, :, 0, :]
    for a in (internal, calls):
        if (
            a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or (a < -1e-12).any()
            or (a > 1 + 1e-12).any()
        ):
            raise ValueError("Invalid accuracy or call probability")
    low = np.empty((3, 3, 3))
    high = np.empty_like(low)
    radius = np.empty_like(low)
    scenarios = _corners()
    for n, (first, second) in enumerate(((0, 2), (5, 2), (0, 1))):
        targets = (-0.002, -0.002, 0.15) if n < 2 else (0.005, 0.005, 0.0)

        def cell(f, q, m, first=first, second=second):
            if m == 2:
                return float(calls[q, second]) - float(calls[q, first])
            return float(internal[m, f, q, first]) - float(internal[m, f, q, second])

        for c, blocks in enumerate(scenarios):
            for m, threshold in enumerate(targets):
                values = [
                    fsum(cell(f, q, m) for f, q in block) / len(block)
                    for block in blocks
                ]
                low[n, c, m] = min(values)
                high[n, c, m] = max(values)
                radius[n, c, m] = _radius(values, threshold)
    return {"low": low, "high": high, "radius": radius}


def verify(y, z):
    result = _stats(y)
    _check({k: z[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memowitnessshift_policy as p

    result = verify(
        p.io.load(p.budget.file(8015, "score"), p.PINS[8015]),
        p.io.load(p.file(8018, "score"), p.PINS[8018]),
    )
    meta = {
        "run": 8019,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8015, 8017, 8018)],
        "layout": "Enumerate fresh-rate, field and joint distribution corners and bisect the maximum safe fraction. Contrasts by scenario by Qwen gain, Gemma gain and calls saved.",
    }
    if save:
        p.io.save(p.file(8019, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
