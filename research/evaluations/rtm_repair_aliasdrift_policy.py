"""R7045. Soften past confidence between audits without seeing a change time."""

import numpy as np
import rtm_repair_aliasaudit_policy as old

io, PINS = old.io, old.PINS
REG = "ea9fe9349ca23d004bb51e52906df98c270b07da"
N = old.N
GRID = 400
RULES = ("hazard", "plan", "reset16", "always")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-aliasdrift-{label}.json"


DEST = file(7045, "policy")


def projection(grid=GRID):
    """Update from an observed outcome, then predict the next environment.

    Rows index P(high). Columns are no evidence, confirmation and contradiction.
    Apply half-up rounding on the exact fraction to avoid ambiguous floats.
    """
    if not isinstance(grid, int) or grid < 2 or grid > 1000000:
        raise ValueError("Expected a bounded integer grid")
    hi = np.arange(grid + 1)[:, None] * np.array([1, 285, 125])
    lo = (grid - np.arange(grid + 1)[:, None]) * np.array([1, 401, 9])
    num = grid * (lo + 63 * hi)
    den = 64 * (lo + hi)
    return (2 * num + den) // (2 * den), num / den


def transitions():
    return projection()[0]


def plan(to, *, grid=GRID, interpolation=None):
    if interpolation is not None and (
        interpolation.shape != to.shape
        or not np.isfinite(interpolation).all()
        or (interpolation < 0).any()
        or (interpolation > grid).any()
    ):
        raise ValueError("Invalid fractional index")
    if (
        to.shape != (grid + 1, 3)
        or to.dtype.kind not in "iu"
        or (to < 0).any()
        or (to > grid).any()
    ):
        raise ValueError("Invalid belief transition")
    p = np.arange(grid + 1) / grid
    low, high = old.conditional(np.array([0.01, 0.3]))
    err = low + p * (high - low)
    value = np.zeros((N + 1, grid + 1))
    buy = np.zeros((N, grid + 1), bool)
    for t in range(N - 1, -1, -1):
        if interpolation is None:
            future = value[t + 1, to]
        else:
            future = np.interp(interpolation, np.arange(grid + 1), value[t + 1])
        wait, success, failure = future.T
        skip = err + wait
        inspect = old.FEE + success + err * (failure - success)
        buy[t] = inspect < skip - 1e-12
        value[t] = (1 - old.AGREE) * (old.FEE + wait) + old.AGREE * np.where(
            buy[t], inspect, skip
        )
    return value, buy


def report():
    to = transitions()
    value, buy = plan(to)
    return {
        "run": 7045,
        "registration": REG,
        "sources": [PINS[n] for n in (7039, 7042, 7043)],
        "rules": RULES,
        "layout": "Belief index over 400 is probability of high change. Next columns use no new evidence, confirmation and mismatch. Buy is conditional on agreement. Value is the remaining predicted cost. No realized change time enters planning.",
    }, {"next": to, "value": value, "buy": buy}


if __name__ == "__main__":
    io.save(DEST, *report())
