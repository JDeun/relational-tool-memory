"""R4961. Can any fixed convex mixture improve every protected slice?"""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

REG = "39890b3804621558d1ddb20f4d92cee9d8fcbb8f"
LOCK = "aa9211e08c4b4311f0a56be017716336cb7d9ff13c12f67e184b9f854600faa3"
TOL = 1e-12


def pair_minimax(matrix):
    # Minimize the upper envelope over vertices and edges of the row simplex.
    m, n = matrix.shape
    left, right = np.triu_indices(n, 1)
    v = int(matrix.max(1).argmin())
    best = matrix[v].max()
    weights = np.eye(m)[v]
    for i, j in itertools.combinations(range(m), 2):
        a = matrix[i]
        b = matrix[j] - a
        denom = b[left] - b[right]
        ok = denom != 0
        roots = (a[right] - a[left])[ok] / denom[ok]
        roots = roots[(roots > 0) & (roots < 1)]
        if not len(roots):
            continue
        peaks = (a + roots[:, None] * b).max(1)
        pos = peaks.argmin()
        if peaks[pos] < best:
            best = peaks[pos]
            weights = np.zeros(m)
            weights[i], weights[j] = 1 - roots[pos], roots[pos]
    assert weights.min() >= 0 and abs(weights.sum() - 1) < 1e-14
    assert abs((weights @ matrix).max() - best) < 1e-14
    return weights


def witness(g, keys, methods):
    assert not g[:, 0, 0].any()
    slopes = 2 * g[:, 0, 1:]
    u = pair_minimax(slopes)
    v = pair_minimax(-slopes.T)
    upper = u @ slopes
    lower = slopes @ v
    assert lower.min() <= upper.max() + 1e-14
    row = {
        "keys": keys,
        "guardWeights": dict(zip(keys, u.tolist(), strict=True)),
        "methodWeights": dict(zip(methods[1:], v.tolist(), strict=True)),
        "mixtureSlopes": upper.tolist(),
        "guardSlopes": lower.tolist(),
        "single": [k for k, s in zip(keys, slopes, strict=True) if s.max() < -TOL],
        "upper": float(upper.max()),
        "lower": float(lower.min()),
        "status": "unresolved",
    }
    curvature = g[:, 0, 1:, None] + g[:, None, 0, 1:] - g[:, 1:, 1:]
    assert np.linalg.eigvalsh(curvature).min() > -1e-14
    if upper.max() < -TOL:
        row["status"] = "excluded"
    elif lower.min() > TOL:
        c = v @ curvature @ v
        mask = c > 0
        t = min(1.0, float((lower[mask] / (2 * c[mask])).min(initial=1.0)))
        values = t * lower - t * t * c
        w = np.r_[1 - t, t * v]
        assert abs(w @ g @ w - values).max() < 1e-14 and values.min() > 0
        row.update(status="feasible", step=t, gains=values.tolist())
    return row


def check():
    # Interior minimax solution, a tie and a gap requiring three supports.
    for k in (2, 3):
        a = np.eye(k)
        assert (pair_minimax(a) @ a).max() == 0.5
        assert (a @ pair_minimax(-a.T)).min() == (0.5 if k == 2 else 0)
    for sign, status in [(-1, "excluded"), (0, "unresolved"), (1, "feasible")]:
        x = np.array([0, 0.1, 0.2])
        g = (x[:, None] + x) * sign * 0.05 - np.outer(x, x)
        r = witness(g[None], ["only"], ["base", "a", "b"])
        assert r["status"] == status
    rng = np.random.default_rng(4961)
    error = 0.0
    for _ in range(128):
        a = rng.uniform(-1, 1, (2, 9))
        t = np.linspace(0, 1, 1025)
        grid = (a[0] + t[:, None] * (a[1] - a[0])).max(1).min()
        diff = grid - (pair_minimax(a) @ a).max()
        assert -1e-14 <= diff <= abs(a[1] - a[0]).max() / 2048 + 1e-14
        error = max(error, float(diff))
    return error


def report():
    base = Path("research/results")
    src = base / "rtm-autoresearch-4960-mixture-score.json"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == LOCK
    ref = json.loads(src.read_text())
    data = []
    for i, h in enumerate(ref["inputs"]):
        p = base / f"rtm-autoresearch-{4956 + i}-mixture.npz"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h
        with np.load(p) as z:
            assert (
                z["panels"].tolist() == ref["keys"]
                and z["methods"].tolist() == ref["methods"]
            )
            if i == 0:
                arms = z["arms"].tolist()
            assert z["arms"].tolist() == arms
            data.append(z["gains"])
    g = np.mean(data, 0)
    assert g.shape == (24, 3, 10, 10) and np.isfinite(g).all()
    result = {a: {} for a in arms}
    for env, sched in itertools.product(
        ["*", "shifted", "usual"], ["*", "alarm", "fourth"]
    ):
        idx = []
        for i, key in enumerate(ref["keys"]):
            e, s, phase = key.split("/")
            if phase != "all" and env in ("*", e) and sched in ("*", s):
                idx.append(i)
        assert len(idx) == 5 * 2 ** ((env == "*") + (sched == "*"))
        for a, arm in enumerate(arms):
            result[arm][env + "/" + sched] = witness(
                g[idx, a], [ref["keys"][i] for i in idx], ref["methods"]
            )
    return {
        "run": 4961,
        "registration": REG,
        "source": LOCK,
        "methods": ref["methods"],
        "gridGap": check(),
        "results": result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
