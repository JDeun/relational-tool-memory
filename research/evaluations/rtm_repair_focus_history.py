"""R6408. Quantify how much history warrants trusting or reversing audits."""

from math import comb

import numpy as np
import rtm_repair_focus_drift as drift

io = drift.io
PINS = drift.PINS
DEST = drift.score.data.file(6408, "history")
COUNTS = (8, 32)


def hits(r):
    # A tied audit is an independent fair coin. The majority estimates the
    # previous strong/weak state, not the next experience itself.
    strong = sum(
        comb(4, j) * 0.8**j * 0.2 ** (4 - j) * (1 if j > 2 else 0.5 if j == 2 else 0)
        for j in range(5)
    )
    consistent = strong * 0.8 + (1 - strong) * 0.2
    return (1 - r) * consistent + r * (1 - consistent)


def infer(n, grid):
    q = hits(grid)
    mass = np.array([comb(n, h) * q**h * (1 - q) ** (n - h) for h in range(n + 1)]).T
    np.testing.assert_allclose(mass.sum(1), 1, rtol=0, atol=1e-14)
    posterior = mass.T / mass.sum(0)[:, None]
    low = posterior[:, grid < 0.5].sum(1)
    high = posterior[:, grid > 0.5].sum(1)
    actions = np.where(low >= 0.8, 0, np.where(high >= 0.8, 2, 1))
    weights = mass @ np.eye(3)[actions]
    return {
        "mass": mass,
        "posterior": posterior,
        "mean": posterior @ grid,
        "action": actions,
        "choice": weights,
    }


def report():
    rows = {"hit": hits(drift.GRID)}
    for n in COUNTS:
        rows.update({k + str(n): v for k, v in infer(n, drift.GRID).items()})
    return {
        "run": 6408,
        "registration": drift.REG,
        "counts": COUNTS,
        "layout": "Likelihood of the audit majority predicting a resolved episode correctly, binomial likelihood, posterior over drift, posterior mean, action by count and action probabilities by population. Equal prior over the nine specified rates.",
    }, rows


if __name__ == "__main__":
    io.save(DEST, *report())
