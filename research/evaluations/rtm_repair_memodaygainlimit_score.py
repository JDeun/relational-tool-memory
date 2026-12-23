"""R9261. Exact sign-event sweep for every nonnegative global gain."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaygainlimit_data as d


def sweep(values, truth):
    if (
        values.shape != truth.shape
        or values.shape[0] != 2
        or not np.isfinite(values).all()
        or not np.isin(truth, [0, 1]).all()
    ):
        raise ValueError("Need aligned finite endpoint pairs and binary targets")
    v = values.reshape(2, -1)
    target = truth.reshape(2, -1)
    conflict = target[0] != target[1]

    def tally(y):
        correct = y == target
        return np.array(
            [
                correct.sum(),
                correct[:, ~conflict].sum(),
                correct[:, conflict].sum(),
                (y[0, conflict] != y[1, conflict]).sum(),
                correct[:, conflict].all(0).sum(),
            ],
            np.int64,
        )

    # The common factor 1/2 has no effect on strict sign. At an exact
    # root, the crossing output is false, even on a rising branch.
    events = {Fraction(0): []}
    pred = np.empty_like(target, dtype=bool)
    for j, pair in enumerate(v.T):
        a, b = (Fraction.from_float(float(x)) for x in pair)
        common = a + b
        pred[:, j] = common > 0
        for tenant, slope in enumerate((a - b, b - a)):
            if slope:
                x = -common / slope
                if x >= 0:
                    events.setdefault(x, []).append((tenant, j, slope > 0))
    roots = sorted(events)
    rows = []
    for x in roots:
        for t, j, _ in events[x]:
            pred[t, j] = False
        rows.append(tally(pred))
        for t, j, rising in events[x]:
            pred[t, j] = rising
        rows.append(tally(pred))
    curve = np.stack(rows)

    def at(k):
        return curve[sum(2 if r < k else 1 if r == k else 0 for r in roots) - 1]

    checks = np.stack([at(1), at(3)])
    np.testing.assert_array_equal(checks[0], tally(v > 0))
    # Strictly larger score must point at the true institution. Zero
    # contrast can never give opposite decisions, at any finite gain.
    oracle = (
        (conflict & (v[0] > v[1]) & (target[0] == 1))
        | (conflict & (v[1] > v[0]) & (target[1] == 1))
    ).sum()
    return roots, curve, checks, oracle


def grade(values, truth):
    curve = np.full((3, 3, 514, 5), -1, np.int64)
    checks = np.empty((3, 3, 2, 5), np.int64)
    roots = np.full((3, 3, 257), "", dtype=object)
    oracle = np.empty((3, 3), np.int64)
    for i, j in np.ndindex(3, 3):
        points, rows, checks[i, j], oracle[i, j] = sweep(values[i, j], truth[i])
        roots[i, j, : len(points)] = [str(point) for point in points]
        curve[i, j, : len(rows)] = rows
    loss = checks[:, :, 0, 1, None] - curve[..., 1]
    best = np.where(loss <= 4, curve[..., 4], -1).max(2)
    minimum = np.where(curve[..., 4] >= 80, loss, 513).min(2)
    if (best > oracle).any():
        raise ValueError("Impossible count of oriented conflict pairs")
    return {
        "roots": roots.astype(str),
        "curve": curve,
        "checks": checks,
        "best": best,
        "loss": minimum,
        "peak": curve[..., 0].max(2),
        "possible": best >= 80,
        "oracle": oracle,
    }


def report():
    raw = d.read(9260)
    return {
        "run": 9261,
        "registration": d.REG,
        "sources": [d.PINS[9260]],
        "panels": d.PANELS,
        "arms": d.ARMS,
        "layout": "Roots as rationals with empty padding. Rows alternate exact root and immediately following open interval. Metrics hits/agree/conflict/different/both; unused rows -1. Checks at 1 and 3. Best both at <=4 agreement loss; minimum signed loss reaching 80 both or 513 if infeasible. Oracle allows individual gains.",
    }, grade(raw["values"], raw["truth"])


if __name__ == "__main__":
    d.io.save(d.file(9261, "score"), *report())
