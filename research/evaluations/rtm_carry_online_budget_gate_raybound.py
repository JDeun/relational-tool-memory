"""R5189. Bound the best common fallback fraction even with held outcomes revealed."""

import hashlib
import json
from pathlib import Path

import numpy as np

REG = "430dafabf46a78969c2c67ad43c5f74f1cc09ea3"
LOCKS = {
    "5186-gate-maskfit": "9d9bb93a7c044f60d980a2cfc04ae9ac7659eaeb9953f7e14e1099bad6bab5d1",
    "5188-gate-fallback": "bef736495a8acbdde760cfc9c42b0d1541c51f85ca299d30340ba99f1b73dd4b",
}
TOL = 1e-14
LIMIT = 1e-11


def source(name):
    path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / f"rtm-autoresearch-{name}.json"
    )
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == LOCKS[name]
    return json.loads(raw)


def bound(start, linear, bend):
    """Lower bound by evaluation and upper bound by two global tangent lines."""
    assert np.isfinite([start, linear, bend]).all() and bend.min() >= -TOL
    left, right = 0.0, 1.0

    def values(t):
        return start + t * (linear - t * bend)

    def plane(t):
        v = values(t)
        i = int(v.argmin())
        slope = float(linear[i] - 2 * t * bend[i])
        # For a possibly tiny convex term the tangent error is at most -bend.
        intercept = float(v[i] - slope * t + max(0.0, -bend[i]))
        return i, slope, intercept

    for _ in range(54):
        mid = (left + right) / 2
        if plane(mid)[1] > 0:
            left = mid
        else:
            right = mid
    i, a, b = plane(left)
    j, c, d = plane(right)
    probes = [0.0, 1.0]
    if a != c:
        probes.append(float(np.clip((d - b) / (a - c), 0, 1)))
    upper = max(min(a * t + b, c * t + d) for t in probes) + 1e-15
    t = (left + right) / 2
    lower = float(values(t).min())
    assert lower <= upper and upper - lower < 1e-12
    decision = (
        "infeasible"
        if upper < -LIMIT
        else "feasible"
        if lower > LIMIT
        else "unresolved"
    )
    return {
        "at": t,
        "lower": lower,
        "upper": upper,
        "decision": decision,
        "planes": [[i, a, b], [j, c, d]],
        "margins": values(t).tolist(),
    }


def report():
    old, new = map(source, LOCKS)
    assert old["keys"] == new["keys"] and new["source"] == LOCKS["5186-gate-maskfit"]
    main = np.array([k.endswith("/all") for k in old["keys"]]).reshape(3, 24)
    assert (main.sum(1) == 4).all()
    checks = {}
    results = {}
    for arm, entry in new["results"].items():
        original = old["results"][arm]["after"]["means"]

        def matrix(v):
            return np.array(v).reshape(3, 24)

        odds = matrix(original["odds"])
        target = np.where(main, np.maximum(odds, matrix(original["fixed"])) + TOL, -TOL)
        checks[arm] = {}
        for mode, records in entry["records"].items():
            start = matrix(original[mode])
            half = matrix(entry["half"]["means"][mode])
            bend = 4 * (half - (start + odds) / 2)
            linear = odds - start + bend
            t = np.array([r["fraction"] for r in records])[:, None]
            error = float(
                abs(
                    start
                    + t * (linear - t * bend)
                    - matrix(entry["constrained"]["means"][mode])
                ).max()
            )
            assert error < 1e-12 and bend.min() >= -TOL
            checks[arm][mode] = error
            if mode == "internal":
                results[arm] = [
                    bound(start[h] - target[h], linear[h], bend[h]) for h in range(3)
                ]
    return {
        "run": 5189,
        "registration": REG,
        "sources": LOCKS,
        "keys": old["keys"],
        "checks": checks,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
