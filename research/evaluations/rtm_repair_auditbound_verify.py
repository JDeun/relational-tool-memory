"""R7428. Reconstruct all response combinations and certify both constrained optima."""

import numpy as np
import rtm_repair_auditbound_score as s
from numpy.polynomial import Polynomial
from rtm_repair_auditbound_check import reference

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7428, "verify")


def minimum(coef):
    x = Polynomial([0.0, 1.0])
    poly = sum(
        w * c * x**i * (1 - x) ** (3 - i)
        for i, (w, c) in enumerate(zip((1, 3, 3, 1), coef, strict=True))
    )
    candidates = [0.0, 1.0] + [
        t.real for t in poly.deriv().roots() if abs(t.imag) < 1e-10 and 0 < t.real < 1
    ]
    return min(poly(t) for t in candidates), poly


def certify(law, policy, x, y):
    # Mean coefficient of each count under the registered five equally likely rates.
    avg = np.mean(
        [
            [(1 - c) ** 3, 3 * c * (1 - c) ** 2, 3 * c * c * (1 - c), c**3]
            for c in (0, 0.25, 0.5, 0.75, 1)
        ],
        0,
    )
    gain = 0.15 * avg @ (law[0] - law[1])
    c = np.r_[gain, -gain]
    change = 0.3 * np.vstack([-law[0], law[1]])
    a = np.concatenate([np.hstack([change, -change]), np.eye(40)])
    b = np.array([0.005] * 8 + [0.5] * 40)
    if (
        not np.isfinite(np.r_[x, y]).all()
        or min(x.min(), y.min(), (b - a @ x).min(), (a.T @ y - c).min()) < -1e-9
    ):
        raise ValueError("Infeasible solution")
    if abs(c @ x - b @ y) > 1e-9:
        raise ValueError("Primal and dual objectives differ")
    np.testing.assert_allclose(policy[0], 0.5 + x[:20] - x[20:], rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        gain @ (policy[1] - 0.5), 0.5 * abs(gain).sum(), rtol=0, atol=1e-10
    )
    return np.array([0.8 + c @ x, 0.8 + b @ y, 0.8 + gain @ (policy[1] - 0.5)])


def report():
    f = io.load(p.DEST, PINS[7426])
    y = io.load(s.DEST, PINS[7427])
    states, law = reference()
    np.testing.assert_array_equal(f["states"], states)
    np.testing.assert_allclose(f["law"], law, atol=1e-12, rtol=0)
    cert = np.stack(
        [
            certify(*a)
            for a in zip(law, f["policy"], f["primal"], f["dual"], strict=True)
        ]
    )
    rates = np.zeros((2, 2, 2, 8))
    worst = np.zeros((2, 2, 2))
    for i, j, e in np.ndindex(2, 2, 2):
        prob = law[i, e] @ f["policy"][i, j]
        h, q = [(0.95, 0.65), (0.65, 0.95)][e]
        coef = prob * h + (1 - prob) * q
        np.testing.assert_allclose(y["coefficients"][i, j, e], coef, rtol=0, atol=1e-12)
        worst[i, j, e], poly = minimum(coef)
        rates[i, j, e] = poly((np.arange(8) + 0.5) / 8)
        v, c = y["minimum"][i, j, e]
        if not (0 <= c <= 1 and abs(v - poly(c)) < 1e-10):
            raise ValueError("Minimum location inconsistent")
    np.testing.assert_allclose(y["minimum"][..., 0], worst, rtol=0, atol=1e-10)
    np.testing.assert_allclose(y["rates"], rates, rtol=0, atol=1e-12)
    avg = rates.mean((2, 3))
    np.testing.assert_allclose(avg, y["mean"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        y["useful"], (avg[:, 0] >= 0.81 - 1e-12) & (worst[:, 0].min(1) >= 0.795 - 1e-10)
    )
    np.testing.assert_equal(
        y["control"].item(), bool(avg[1, 0] - avg[0, 0] >= 0.005 - 1e-12)
    )
    return {
        "run": 7428,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7426, 7427)],
        "layout": "Training accuracy from primal, dual and free optimum. Recomputed test mean and continuous minima by strategy, table, environment.",
    }, {"certificate": cert, "test": avg, "minimum": worst}


if __name__ == "__main__":
    io.save(DEST, *report())
