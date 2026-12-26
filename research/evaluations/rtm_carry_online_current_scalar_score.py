"""R2200–2201. Test a training optimum and certify simultaneous scalar gains."""

import json
import sys
from itertools import pairwise

import numpy as np
import rtm_carry_online_current_scalar as trial
import torch

prior = trial.previous
review = prior.review
FORECAST = "10b190dabaefcc40bff03d4e3ac15529456e7c0be9cc3abd2ee65b5cf0ea0804"


def roots(poly, a, b):
    A, B, C = poly
    if A == 0:
        raw = [] if B == 0 else [-C / B]
    elif C == 0:
        raw = [0.0, -B / A]
    else:
        disc = B * B - 4 * A * C
        if disc < 0:
            return []
        u = -0.5 * (B + np.copysign(np.sqrt(disc), B))
        raw = [u / A, C / u]
    return [float(r) for r in raw if a < r < b]


def joint(total, restored):
    # Minimize the upper envelope of the two losses on each clip interval.
    points = np.union1d(trial.knots(total), trial.knots(restored))
    candidates = set(points)
    intervals = []
    regions = []
    err = 0.0
    for a, b in pairwise(points):
        left, right = (trial.quadratic(z, (a + b) / 2) for z in (total, restored))
        split = {float(a), float(b)}
        for z, poly in ((total, left), (restored, right)):
            split.update(roots(poly, a, b))
            A, B, _ = poly
            if A > 0 and a < -B / (2 * A) < b:
                candidates.add(-B / (2 * A))
            for x in (a, (a + b) / 2, b):
                err = max(err, abs(np.polyval(poly, x) - trial.value(z, x)))
        candidates.update(split)
        candidates.update(roots(left - right, a, b))
        for x, y in pairwise(sorted(split)):
            m = (x + y) / 2
            if max(np.polyval(left, m), np.polyval(right, m)) < 0:
                intervals.append([x, y])
        regions.append([float(a), float(b), left.tolist(), right.tolist()])
    assert err < 1e-12
    worst, _, best = min(
        (max(trial.value(total, a), trial.value(restored, a)), abs(a), a)
        for a in candidates
    )
    return {
        "regions": regions,
        "jointIntervals": intervals,
        "best": float(best),
        "maxMinGain": float(-worst),
        "maxError": float(err),
        "joint": bool(worst < 0),
        "nearBoundary": bool(0 < -worst <= 1e-12),
    }


def report(lock):
    assert trial.model.sha(trial.PATH) == lock
    result = trial.prepare()
    with np.load(trial.PATH) as f:
        assert set(result) == set(f.files)
        for k, v in result.items():
            np.testing.assert_array_equal(f[k], v)
    _, p, _, _ = prior.validate(FORECAST)
    q, d = trial.inputs(trial.data.load(trial.LOCK), "test_")
    np.testing.assert_array_equal(q, p[prior.NAMES.index("relationOff")])
    raw, masks = review.previous.risks(np.concatenate([p, result["forecast"][None]]))
    _, _, _, y, _, _ = review.previous.score.prior.prev.source.direct.load()
    draws = review.paired.draws()
    primary = {
        k: {
            name: review.paired.estimate(raw[i] - raw[-1], draws, masks[name])
            for name in prior.previous.PHASES
        }
        for i, k in enumerate(prior.NAMES)
        if k in ("internal", "relationOff", "direct", "mlp", "constant")
    }
    internal = all(
        primary["internal"][k]["bounds"][1] < 0 for k in ("all", "returnedRule")
    )
    z = [
        trial.terms(q, d, y.reshape(384, 64), masks[k].reshape(384, 64))
        for k in ("all", "returnedRule")
    ]
    checks = joint(*z)
    for key, values in zip(("all", "returnedRule"), z, strict=True):
        a, v = trial.optimum(values)
        checks[key] = {"oracleCoefficient": a, "gain": -v}
        np.testing.assert_allclose(
            -trial.value(values, result["coefficient"]),
            primary["relationOff"][key]["mean"],
            rtol=0,
            atol=1e-13,
        )
    return {
        "run": 2201,
        "source": lock,
        "comparison": FORECAST,
        "draws": len(draws),
        "scalarBrier": float(raw[-1].mean()),
        "coefficient": float(result["coefficient"]),
        "leaveRange": [float(result["leave"].min()), float(result["leave"].max())],
        "positiveLeave": int((result["leave"] > 0).sum()),
        "trainingGain": float(result["gain"]),
        "scalarOver": primary,
        "internalPass": internal,
        "diagnostic": checks,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
