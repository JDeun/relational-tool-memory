"""R5345. Certify the limits of randomizing the restriction before and after new evidence."""

import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

REG = "3eddc33f0e3359d6947567c3e4e845fd33a0fab1"
ROOT = Path(__file__).resolve().parents[1] / "results"
LOCK = "efd6daf9550e3f70f578552e3eb7f741243ece8e3666c6b54de21b943cf96faa"
TOL = 1e-12


def certify(g):
    """Maximize the minimum of affine functions on a square. Columns are U,E,L,A."""
    if not (g.ndim == 2 and len(g) > 0 and g.shape[1] == 4 and np.isfinite(g).all()):
        raise ValueError("Expected four finite gains per restriction")
    if abs(g[:, 0] + g[:, 3] - g[:, 1] - g[:, 2]).max() > TOL:
        raise ValueError("The complementary timing controls must sum to the same gain")
    scale = max(float(abs(g).max()), 1e-16)
    u, e, l, _ = g.T / scale
    # Include the four faces of the probability box in the vertex search.
    normals = np.vstack(
        [
            np.column_stack([u - e, u - l, np.ones_like(u)]),
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
        ]
    )
    bound = np.r_[u, 0.0, 1.0, 0.0, 1.0]
    ids = np.asarray(list(combinations(range(len(bound)), 3)))
    rows = normals[ids]
    crosses = np.cross(np.roll(rows, -1, axis=1), np.roll(rows, -2, axis=1))
    det = (rows[:, 0] * crosses[:, 0]).sum(1)
    good = np.abs(det) > 1e-14
    ids = ids[good]
    cofactor = crosses[good] / det[good, None, None]
    # Dual candidates balance x and y after accounting for the box.
    dual = cofactor[:, :, 2]
    pts = (cofactor[:, :, :2] * bound[ids][..., None]).sum(1).clip(0, 1)
    vertices = np.column_stack([np.ones(len(pts)), pts, pts.prod(1)])
    mass = vertices @ np.array(
        [[1.0, 0, 0, 0], [-1, 1, 0, 0], [-1, 0, 1, 0], [1, -1, -1, 1]]
    )
    # Evaluate every vertex using actual payoffs, independent of the bound solver.
    best = -np.inf
    for block in range(0, len(pts), 4096):
        value = (mass[block : block + 4096] @ g.T).min(1)
        j = value.argmax()
        if value[j] > best:
            best = value[j]
            ix = block + j
    x, y = pts[ix]
    probs = np.array([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y])
    assert (probs >= 0).all() and abs(probs.sum() - 1) < 1e-12
    lower = float((g @ probs).min())
    use = (dual >= -1e-10).all(1)
    ids, dual = ids[use], dual[use]
    raw = np.maximum(dual, 0) * (ids < len(g))
    assert (raw.sum(1) > 0).all()
    raw /= raw.sum(1, keepdims=True)
    maxima = (raw[:, :, None] * g[ids.clip(max=len(g) - 1)]).sum(1).max(1)
    j = maxima.argmin()
    weights = np.bincount(ids[j], raw[j], minlength=len(g) + 4)[: len(g)]
    assert (weights >= 0).all() and abs(weights.sum() - 1) < 1e-12
    upper = float((weights @ g).max())
    assert abs(lower - upper) <= TOL, (lower, upper)
    return {
        "rates": [float(x), float(y)],
        "lower": lower,
        "upper": upper,
        "weights": weights.tolist(),
        "verdict": "positive"
        if lower > TOL
        else "negative"
        if upper < -TOL
        else "boundary",
    }


def report(path=ROOT / "rtm-autoresearch-5344-duration-trigger.json"):
    assert sha256(path.read_bytes()).hexdigest() == LOCK
    d = json.loads(path.read_text())
    assert d["run"] == 5344 and d["windowMethods"] == [
        "trigger",
        "prior",
        "unbounded",
        "always",
        "beforeOnly",
    ]
    names = d["methods"]
    controls = ["F", "odds", "prior", "minimax"]
    groups = {}
    for key, gains in d["gains"].items():
        w = np.asarray(gains)
        avg = np.asarray(d["blocks"][key]).mean(0)
        for i, rate in enumerate(d["rates"]):
            for j, arm in enumerate(d["arms"]):
                chosen = w[:, i, j][:, [2, 4, 0, 3]]
                target = max(float(avg[i, j, names.index(n)]) for n in controls)
                rows = {
                    f"{arm}/{key}/{rate}/{name}": v
                    for name, v in zip(d["windows"], chosen, strict=True)
                }
                rows[next(iter(rows))] = chosen[0] - target
                groups[f"{arm}/{key}/{rate}"] = rows
    assert len(groups) == 16
    allrows = {k: v for row in groups.values() for k, v in row.items()}

    def solve(rows):
        g = np.stack(list(rows.values()))
        return {"constraints": list(rows), **certify(g)}

    global_results = {}
    for a in [*d["arms"], "both"]:
        rows = {
            k: v for k, v in allrows.items() if a == "both" or k.startswith(a + "/")
        }
        guards = {k: v for k, v in rows.items() if not k.endswith("/all")}
        global_results[a] = {"guards": solve(guards), "joint": solve(rows)}
    return {
        "run": 5345,
        "registration": REG,
        "source": LOCK,
        "diagnostic": True,
        "controls": controls,
        "rows": {k: v.tolist() for k, v in allrows.items()},
        "timing": ["none", "beforeOnly", "afterOnly", "always"],
        "global": global_results,
        "groups": {k: solve(v) for k, v in groups.items()},
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
