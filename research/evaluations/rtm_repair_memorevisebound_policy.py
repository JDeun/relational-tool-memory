"""R7870. Certify a loss bound using monotonicity of a binomial tail in each rate."""

import numpy as np
import rtm_repair_memoreviseorder_policy as order

io, PINS, src = order.io, order.PINS, order.src
REG = "c4aaa7fd0387cceababfd5a8d2079e068610f3a7"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorevisebound-{label}.json"


DEST = file(7870, "policy")
RATES = order.RATES
NAMES = ("certified", "chronological", "audit 12", "one less", "one more", "known")


def tails(a, b):
    i, j = np.indices((13, 13))
    return np.stack([a.T @ (j - i >= t) @ b for t in range(1, 14)])


def bounds():
    grid = np.arange(101) / 200
    mass = order.law(12, grid)
    prob = tails(mass, mass)
    i, j = np.tril_indices(101)
    lower = (prob[:, i, j] * ((i - j) / 200)).max(1)
    # P(B-A >= t) is nonincreasing in e, nondecreasing in f. Maximize
    # it and (e-f) separately on each closed cell, including the diagonal.
    i, j = np.tril_indices(100)
    upper = (prob[:, i, j + 1] * ((i + 1 - j) / 200)).max(1)
    if (lower > upper + 1e-12).any():
        raise ValueError("Invalid enclosure")
    return lower, upper


def policy():
    lower, upper = bounds()
    threshold = int(np.flatnonzero(upper <= 0.01)[0]) + 1
    if not 2 <= threshold <= 12:
        raise ValueError("Cannot test both neighbors")
    a, b = RATES.T
    exact = tails(order.law(12, a), order.law(12, b)).diagonal(axis1=1, axis2=2)
    q = np.stack(
        [
            exact[threshold - 1],
            a * 0,
            order.reverse(12, RATES),
            exact[threshold - 2],
            exact[threshold],
            (1 + np.sign(b - a)) / 2,
        ],
        1,
    )
    return {
        "lower": lower,
        "upper": upper,
        "threshold": np.array(threshold),
        "reverse": q.clip(0, 1),
        "rates": RATES,
    }


def report():
    return {
        "run": 7870,
        "registration": REG,
        "sources": [],
        "policies": NAMES,
        "layout": "Lower and upper bounds at thresholds 1..13, unit 1/200, audits per source 12, worst expected excess loss for e>=f. Reversal probability by regime and policy.",
    }, policy()


if __name__ == "__main__":
    io.save(DEST, *report())
