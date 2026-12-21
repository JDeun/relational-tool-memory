"""R6842. Ideal choices along the interval between a linear and live intervention."""

from bisect import bisect_left, bisect_right
from fractions import Fraction
from itertools import pairwise

import numpy as np
import rtm_repair_impulse_data as data

io, PINS = data.io, data.PINS
REG = "379dc9dc9f4726da3f054798054e123aab44a65f"
EPS = Fraction(1, 10**12)
RANGES = ("tangent", "tangentInternal", "offTangent", "offInternal", "joint", "free")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-envelope-{label}.json"


DEST = file(6842, "bound")


def optimize(signals, reward, live, tangent, off):
    """Enumerate every change in action, keeping isolated ties as candidates."""
    if (
        not len(signals)
        or signals.shape != (len(reward), 2)
        or reward.ndim != 1
        or not np.isfinite(signals).all()
        or not np.isfinite(reward).all()
        or any(not 0 <= p <= 1 for p in (live, tangent, off))
    ):
        raise ValueError("Invalid two-source signals or probabilities")
    points = [Fraction(float(p)) for p in (live, tangent, off)]
    l, t, o = points
    windows = (
        (t, t),
        (t, l),
        (o, t),
        (o, l),
        (min(points), max(points)),
        (Fraction(0), Fraction(1)),
    )
    cuts = {Fraction(0), Fraction(1), *points}
    boundaries = []
    for row in signals:
        x, y = (Fraction(float(v)) for v in row)
        if x + y == 0:
            boundaries.append((None, None, int(-y > EPS) - int(-y < -EPS)))
            continue
        lo, hi = sorted(((y - EPS) / (x + y), (y + EPS) / (x + y)))
        cuts.update(r for r in (lo, hi) if 0 <= r <= 1)
        boundaries.append((lo, hi, 1 if x + y > 0 else -1))
    ends = sorted(cuts)
    grid = sorted(ends + [(a + b) / 2 for a, b in pairwise(ends)])
    signs = np.zeros((len(grid), len(signals)), dtype=np.int8)
    for i, (lo, hi, d) in enumerate(boundaries):
        if lo is None:
            signs[:, i] = d
        else:
            signs[: bisect_left(grid, lo), i] = -d
            signs[bisect_right(grid, hi) :, i] = d
    # A common power-of-two denominator represents every binary64 reward exactly.
    ratios = [float(r).as_integer_ratio() for r in reward]
    denom = max(b for _, b in ratios)
    numerators = np.asarray([a * (denom // b) for a, b in ratios], dtype=object)
    totals = signs @ numerators
    picks = []
    for bounds in windows:
        start = bisect_left(grid, min(bounds))
        stop = bisect_right(grid, max(bounds))
        picks.append(start + int(np.argmax(totals[start:stop])))
    scale = denom * len(reward)
    rate = np.asarray(
        [
            float(Fraction(491, 800) + Fraction(171 * totals[k], 800 * scale))
            for k in picks
        ]
    )
    return rate, [str(grid[k]) for k in picks], signs[picks], len(grid)


def report():
    h = io.load(data.DEST, PINS[6835])["history"].sum(-1, dtype=np.float64)
    policy = io.load(data.file(6838, "policy"), PINS[6838])
    score = io.load(data.file(6839, "score"), PINS[6839])
    test = io.load(data.file(6841, "decision"), PINS[6841])
    edge = np.broadcast_to(score["edge"][:, None], h.shape[:-1])
    rows = [
        [
            optimize(h[i].reshape(64, 2), edge[i].ravel(), *model[[0, 1, 3], i])
            for i in range(48)
        ]
        for model in policy["probability"]
    ]
    rate, picks, signs, grids = (
        np.asarray([[r[k] for r in model] for model in rows]) for k in range(4)
    )
    rate = rate.transpose(0, 2, 1)
    signs = signs.transpose(0, 2, 1, 3)
    mean = rate.mean(-1)
    for inner, outer in ((0, 1), (0, 2), (1, 4), (2, 4), (3, 4), (4, 5)):
        if np.any(rate[:, inner] > rate[:, outer]):
            raise ValueError("Nested interval maximum decreased")
    np.testing.assert_array_equal(
        signs[:, 0], policy["choice"][:, 1].reshape(2, 48, 64)
    )
    np.testing.assert_allclose(
        rate[:, 0], score["path"][:, 1].mean((2, 3, 4)), atol=1e-12, rtol=0
    )
    best = test["rate"][:, 1:8].max(-1)
    tangent_gain = mean[:, 1] - mean[:, 0]
    joint_gain = mean[:, 4] - mean[:, 2]
    return {
        "run": 6842,
        "registration": REG,
        "sources": [PINS[n] for n in (6835, 6838, 6839, 6841)],
        "models": data.MODELS,
        "ranges": RANGES,
        "layout": "Maxima by model, interval, request. Pick is the first maximizing rational on the grid. Signs add 64 outcomes in damage, population, path order. Grid size by model and request. Best gap compares the off-to-live oracle with the strongest fixed control. This is a retrospective ceiling.",
    }, {
        "rate": rate,
        "pick": picks.transpose(0, 2, 1),
        "sign": signs,
        "gridSize": grids,
        "mean": mean,
        "tangentGain": tangent_gain,
        "jointGain": joint_gain,
        "bestGap": mean[:, 3] - best,
        "freeGap": mean[:, 5] - best,
        "predictions": np.stack([tangent_gain, joint_gain], 1) < 0.01,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
