"""CLEW. A public analytic check of a neutral position under distribution shift.

No simulation, fitted checkpoint, device records, or choice based on evaluation.
"""

import json
import math
from itertools import product
from statistics import NormalDist

TOL = 1e-12
BASE = (1.0, 0.0)
SUBTRACT = (1.0, -1.0)
RHO = (-0.5, 0.0, 0.5)
LEAK = (0.0, 0.5, 1.0)
TAU = (0.0, 1.0, 3.0)
CDF = NormalDist().cdf


def covariance(tau, rho):
    if tau < 0 or abs(rho) >= 1:
        raise ValueError("Require a nonnegative scale and nonsingular noise")
    return (tau * tau + 0.25, tau * tau + 0.5 * rho, tau * tau + 1.0)


def optimal(tau, rho, gamma):
    # Direction of inverse covariance times the class-conditional mean.
    xx, xz, zz = covariance(tau, rho)
    return (zz - xz * gamma, xx * gamma - xz)


def hit(w, tau, rho, gamma):
    a, b = w
    xx, xz, zz = covariance(tau, rho)
    var = a * a * xx + 2 * a * b * xz + b * b * zz
    if var <= 0:
        raise ValueError("Degenerate direction")
    return CDF((a + b * gamma) / math.sqrt(var))


def latent(w, tau, rho, gamma):
    # Independently recover the variance by adding the three independent
    # latent noises, instead of using the two correlated measurements.
    a, b = w
    norm = math.hypot(tau * (a + b), 0.5 * a + rho * b, b * math.sqrt(1 - rho * rho))
    return 0.5 * math.erfc(-(a + b * gamma) / (math.sqrt(2) * norm))


def projection_error(w):
    # Linear memory edit before projection versus separate scalar projections.
    a, b = w
    axis = [-0.15, 0.7, 0.8]

    def dot(x):
        return math.fsum(p * q for p, q in zip(axis, x, strict=True))

    err = 0.0
    for v in product((-1.0, 0.0, 1.0), repeat=6):
        x, z = v[:3], v[3:]
        memory = dot([a * u + b * t for u, t in zip(x, z, strict=True)])
        direct = a * dot(x) + b * dot(z)
        err = max(err, abs(memory - direct))
    return err


def cases():
    rows = []
    max_prob = max_proj = 0.0
    for rho, gamma in product(RHO, LEAK):
        fixed = {
            "raw": BASE,
            "subtract": SUBTRACT,
            "neutralTrain": optimal(1, rho, 0),
            "train": optimal(1, rho, gamma),
        }
        for tau in TAU:
            w = {**fixed, "oracle": optimal(tau, rho, gamma)}
            p = {k: hit(direction, tau, rho, gamma) for k, direction in w.items()}
            if max(p.values()) > p["oracle"] + TOL:
                raise ArithmeticError("Oracle check failed")
            for key, direction in w.items():
                max_prob = max(
                    max_prob, abs(latent(direction, tau, rho, gamma) - p[key])
                )
                max_proj = max(max_proj, projection_error(direction))
            rows.append({"rho": rho, "gamma": gamma, "tau": tau, "rates": p})
    if max(max_prob, max_proj) > TOL:
        raise ArithmeticError("Mismatch between representations")
    return rows, max_prob, max_proj


def summary(rows, method):
    def delta(r):
        return r["rates"][method] - r["rates"]["raw"]

    gains = [delta(r) for r in rows]
    worst = min(rows, key=delta)
    return {
        "win": sum(v > TOL for v in gains),
        "tie": sum(abs(v) <= TOL for v in gains),
        "lose": sum(v < -TOL for v in gains),
        "minDelta": min(gains),
        "maxDelta": max(gains),
        "firstMinimum": {k: worst[k] for k in ("rho", "gamma", "tau")},
    }


def report():
    rows, p_err, proj_err = cases()
    neutral = [r for r in rows if r["gamma"] == 0]
    results = {name: summary(rows, name) for name in rows[0]["rates"]}
    return {
        "fixedTrainSafe": results["train"]["lose"] == 0,
        "leakCanHurt": any(
            r["gamma"] > 0 and r["rates"]["subtract"] + TOL < r["rates"]["raw"]
            for r in rows
        ),
        "neutralSubtract": summary(neutral, "subtract"),
        "neutralLearned": summary(neutral, "train"),
        "overall": results,
        "maxProbabilityDifference": p_err,
        "maxProjectionDifference": proj_err,
        "cases": rows,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
