"""R847. Can old and recent reliability checks be combined without assuming persistence?"""

from functools import lru_cache
from math import comb

import numpy as np
import rtm_pair_calibration as cal


def evidence(k, n):
    # Integral of p^k (1-p)^(n-k) under a uniform prior.
    return 1 / ((n + 1) * comb(n, k))


def posterior(old, recent):
    shared = evidence(old + recent, 80)
    reset = evidence(old, 64) * evidence(recent, 16)
    same = shared / (shared + reset)
    pooled = (old + recent + 1) / 82
    fresh = (recent + 1) / 18
    return same, {
        "old": cal.estimate(old, 64),
        "recent": min(0.5, fresh),
        "pooled": min(0.5, pooled),
        "ignore": 0.5,
        "adaptive": min(0.5, same * pooled + (1 - same) * fresh),
    }


def evaluate(pairs, y, novel):
    arms = lru_cache(maxsize=None)(cal.losses(pairs, y))
    names = tuple(posterior(0, 0)[1])
    grid = [posterior(i, j) for i in range(65) for j in range(17)]
    table = {k: np.stack([arms(rates[k]) for _, rates in grid]) for k in names}
    same = np.array([w for w, _ in grid])
    tables = []
    cases = []
    for past, current in cal.STABLE + cal.SHIFTS:
        mass = np.outer(cal.binomial(64, past), cal.binomial(16, current)).reshape(-1)
        np.testing.assert_allclose(mass.sum(), 1, rtol=0, atol=1e-14)
        loss = {k: cal.risk(np.tensordot(mass, arr, axes=1), current) for k, arr in table.items()}
        tables.append(loss)
        cases.append(
            {
                "past": past,
                "current": current,
                "meanShared": float(mass @ same),
                "brier": {k: float(v.mean()) for k, v in loss.items()},
                "vs": {k: cal.compare(loss["adaptive"], v, novel) for k, v in loss.items() if k != "adaptive"},
            }
        )
    avg = {k: np.mean([row[k] for row in tables[len(cal.STABLE) :]], axis=0) for k in names}
    shifts = {k: cal.compare(avg["adaptive"], v, novel) for k, v in avg.items() if k != "adaptive"}
    stable = all(c["vs"]["pooled"]["gain"] > -0.0002 for c in cases[: len(cal.STABLE)])
    passed = (
        stable
        and shifts["pooled"]["gain"] >= 0.0005
        and shifts["pooled"]["bounds"][0] > 0
        and shifts["recent"]["gain"] > 0
    )
    return {
        "run": 847,
        "heldTargets": y.size,
        "newTargets": 0,
        "simulatedNoise": True,
        "rows": cases,
        "shiftMean": shifts,
        "stablePass": stable,
        "pass": passed,
    }


if __name__ == "__main__":
    cal.pair.b.decoder.print_report(evaluate(*cal.pair.load()))
