"""R5368. Certify the best safety-constrained continuous blend by a dual upper bound."""

import hashlib
import json

import numpy as np
import rtm_carry_online_budget_stream_timing as timing

REG = "731db2b158a6b97c61495a01a8b2eb6818786f64"
LOCK = "344768bf6e469222b0e7776ed7aed5f1b7c39726e701a60c584160f8f82902e3"
ROOT = timing.SOURCE.parent
CERT = "2e247cfcea22075cc51587c2b613176e9cb0d881a0f5a8f4c035c211e3e7557a"


def features(x):
    return np.r_[1.0, x, -x * x]


def peak(row):
    # The quadratic has no cross term. Its curvature is stored as a positive number.
    b, d = np.split(row[1:], 2)
    if not ((d >= 0).all() and np.isfinite(row).all()):
        raise ValueError("Expected a concave separable quadratic")
    x = np.divide(b, 2 * d, out=(b > 0).astype(float), where=d > 0).clip(0, 1)
    return x, float(row @ features(x))


def certify(objective, guards):
    n = (len(objective) - 1) // 2
    if not (
        n in (1, 2)
        and guards.shape[1] == 2 * n + 1
        and np.isfinite(guards).all()
        and (guards[:, 1 + n :] >= 0).all()
    ):
        raise ValueError("Invalid constraints")
    anchor = np.ones(n)
    safe = guards @ features(anchor)
    if (safe <= 0).any():
        raise ValueError("Need a strictly safe reference")
    weights = np.zeros(len(guards))
    for iteration in range(1500):
        dual = objective + weights @ guards
        x, upper = peak(dual)
        slack = guards @ features(x)
        # Concavity guarantees this interpolation has nonnegative gains.
        loss = np.maximum(-slack, 0.0)
        t = float(np.max(loss / (loss + safe)))
        p = (1 - t) * x + t * anchor
        z = features(p)
        lower = float(objective @ z)
        residual = float((guards @ z).min())
        if abs(upper - lower) <= 2e-14 and residual >= -1e-14:
            assert (weights >= 0).all() and (0 <= p).all() and (p <= 1).all()
            return {
                "x": p.tolist(),
                "lower": lower,
                "upper": upper,
                "minimum": residual,
                "weights": weights.tolist(),
                "iterations": iteration,
                "peak": x.tolist(),
            }
        active = np.union1d(np.flatnonzero(weights), [int(np.argmin(slack))])
        for i in active:
            weights[i] = 0.0
            rest = objective + weights @ guards
            g = guards[i]

            def derivative(w, base=rest, grad=g):
                opt, _ = peak(base + w * grad)
                return grad @ features(opt)

            if derivative(0.0) >= 0:
                continue
            lo, hi = 0.0, 1.0
            while derivative(hi) < 0:
                hi *= 2
                if hi > 1e12:
                    raise ArithmeticError("Unbracketed multiplier")
            for _ in range(55):
                mid = (lo + hi) / 2
                if derivative(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            weights[i] = hi
    raise ArithmeticError("No matching certificate")


def polynomials(old, d):
    if d.shape != old.shape[:-1] + (2,) or not (d >= 0).all():
        raise ValueError("Invalid curvature")
    odds = old[..., 11:12]
    return np.concatenate([odds, old[..., [0, 8]] - odds + d, d], -1)


def diagonal(rows):
    return np.stack(
        [rows[..., 0], rows[..., 1] + rows[..., 2], rows[..., 3] + rows[..., 4]], -1
    )


def read(path, lock):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == lock
    return json.loads(raw)


def report(path=ROOT / "rtm-autoresearch-5367-stream-blend.json"):
    doc = read(path, LOCK)
    previous = read(timing.SOURCE, timing.LOCK)
    frontier = read(ROOT / "rtm-autoresearch-5366-stream-frontier.json", CERT)
    assert doc["test"] == previous["test"] and doc["arms"] == previous["arms"]
    fits = {}
    error = 0.0
    for key in doc["gains"]:
        old = np.asarray(previous["gains"][key])
        z = polynomials(old, np.asarray(doc["windowCurves"][key]))
        fits[key] = z
        for rates, expected in [
            ((0, 0), old[..., 11]),
            ((1, 0), old[..., 0]),
            ((0, 1), old[..., 8]),
            ((1, 1), old[..., 10]),
            (doc["fixed"], np.array(doc["gains"][key])[..., 0]),
        ]:
            error = max(
                error, float(abs(z @ features(np.array(rates)) - expected).max())
            )
    assert error < 1e-12
    results = {}
    for group in ([0], [1], [0, 1]):
        name = "+".join(doc["arms"][j] for j in group)
        avg = []
        guards = []
        labels = []
        for j in group:
            for key, z in fits.items():
                avg.extend(z[0, :, j])
                for k, window in enumerate(doc["windows"][1:], 1):
                    guards.extend(z[k, :, j])
                    labels.extend(
                        f"{doc['arms'][j]}/{key}/{r}/{window}" for r in doc["rates"]
                    )
        objective = np.mean(avg, axis=0)
        guards = np.asarray(guards)
        assert len(guards) == 40 * len(group)
        fit = certify(objective, guards)
        same = certify(diagonal(objective), diagonal(guards))
        old = frontier["results"][name]
        assert fit["upper"] + 1e-12 >= max(same["lower"], old["value"])
        for row in (fit, same):
            row["active"] = [labels[i] for i, w in enumerate(row["weights"]) if w > 0]
        results[name] = {
            "blend": fit,
            "same": same,
            "randomized": old["value"],
            "target": old["target"],
            "impossible": fit["upper"] < old["target"] - 1e-12,
        }
    return {
        "run": 5368,
        "registration": REG,
        "sources": [LOCK, timing.LOCK, CERT],
        "exploratory": True,
        "results": results,
        "error": error,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
