"""R2052. Upper envelope of the Brier advantage at identical routing weights."""

import json
import sys
from itertools import combinations

import numpy as np
import rtm_carry_transfer_size_trial as trial
import torch


def envelope(a, b, y):
    # Map the simplex into the (internal,direct) plane. There is no interior
    # maximum of (direct-y)^2-(internal-y)^2. A degenerate image is a segment.
    assert a.shape == b.shape and len(a) >= 2 and y in (0, 1)
    best = ((b - y) ** 2 - (a - y) ** 2).max(0)
    vertices = best.copy()
    for i, j in combinations(range(len(a)), 2):
        u, v = a[j] - a[i], b[j] - b[i]
        linear = (b[i] - y) * v - (a[i] - y) * u
        curvature = u * u - v * v
        # Only a concave edge with a stationary point in (0,1) matters.
        mask = (linear > 0) & (linear < curvature)
        t = np.divide(linear, curvature, out=np.zeros_like(linear), where=mask)
        val = (b[i] - y + t * v) ** 2 - (a[i] - y + t * u) ** 2
        best = np.maximum(best, val)
    return best, vertices


def panels(x):
    return x.reshape(3, 128, 64).mean((1, 2))


def bounds(a, b, w):
    assert a.shape == b.shape and a.ndim == 4 and w.shape == (a.shape[2],)
    assert w.min() >= 0 and abs(w.sum() - 1) < 1e-14
    np.testing.assert_array_equal(a[0], b[0])

    def average(v):
        return np.einsum("hpt,p->ht", v, w)

    gap = np.abs(a - b).max(0)
    for x in (a, b):
        assert x.min() >= -1e-12 and x.max() <= 1 + 1e-12
    loose = average((2 + 2e-12) * gap)
    high, hard = map(np.stack, zip(*(envelope(a, b, y) for y in (0, 1)), strict=True))
    shared = np.maximum(average(high[0]), average(high[1]))
    discrete = np.maximum(average(hard[0]), average(hard[1]))
    relaxed = average(high.max(0))
    assert (0 <= discrete).all() and (discrete <= shared + 1e-14).all()
    assert (shared <= relaxed + 1e-14).all() and (relaxed <= loose + 1e-14).all()
    return dict(
        zip(
            ("sameTarget", "vertices", "independentTargets", "lipschitz"),
            (panels(v).tolist() for v in (shared, discrete, relaxed, loose)),
            strict=True,
        )
    )


def data(lock):
    p = trial.forecasts(lock)[0]
    pos = trial.NAMES.index
    a = p[[-1, pos("internal08"), pos("internal2B")]]
    b = p[[-1, pos("distilled08"), pos("distilled2B")]]
    return a, b


def report(lock):
    a, b = data(lock)
    rows = {}
    for k, ix in (("small", [0, 1]), ("large", [0, 2]), ("both", [0, 1, 2])):
        rows[k] = bounds(a[ix], b[ix], trial.reuse.W)
    for k in ("small", "large"):
        assert np.all(
            np.array(rows[k]["sameTarget"])
            <= np.array(rows["both"]["sameTarget"]) + 1e-14
        )
    return {
        "run": 2052,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "labelsUsed": False,
        "rows": rows,
        "predictionMet": min(rows["both"]["sameTarget"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
