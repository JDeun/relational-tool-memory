"""R7050. Exact Bellman costs with and without interpolation in planning."""

import numpy as np
import rtm_repair_aliasdrift_verify as drift
import rtm_repair_aliasgrid_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(7050, "verify")
GRIDS = (100, 200, 400, 800, 1600, 3200)


def neighbors(grid, high, low):
    """Return the left node and exact weights scaled by 64 times event mass."""
    den = 64 * (high + low)
    left, remainder = divmod(grid * (63 * high + low), den)
    return left, den - remainder, remainder


def linear(grid, horizon=64):
    """Cancel each transition denominator with its event mass before summing."""
    table = []
    for i in range(grid + 1):
        j = grid - i
        table.append(
            (
                neighbors(grid, i, j),
                neighbors(grid, 285 * i, 401 * j),
                neighbors(grid, 125 * i, 9 * j),
                125 * i + 9 * j,
            )
        )
    total = 500 * grid
    future = [0] * (grid + 1)
    power = 1
    buy = np.zeros((horizon, grid + 1), bool)
    value = np.zeros((horizon + 1, grid + 1))
    for t in reversed(range(horizon)):
        current = []
        for i, (idle, match, mismatch, bad) in enumerate(table):
            # For each event use 64 * mass * V at its unrounded next belief.
            (stay, good, wrong) = (
                left * future[k] + right * future[k + 1]
                for k, left, right in (idle, match, mismatch)
            )
            skip = 500 * stay + 64 * power * (2 * 90 * grid + 25 * bad)
            check = 90 * stay + good + wrong + 64 * power * 2 * total
            # Compare the two conditional costs, excluding the common conflict.
            use = (skip - check) * 10**12 > 25 * 64 * power * 410 * grid
            buy[t, i] = use
            current.append(check if use else skip)
            value[t, i] = current[-1] / (25 * 64 * power * total)
        power *= 64 * total
        future = current
    return buy, value


def plans(grid, horizon=64):
    nearest = drift.solve(horizon, grid)
    buy, value = linear(grid, horizon)
    return {
        "next": nearest["next"],
        "buy": np.stack([nearest["buy"], buy]),
        "value": np.stack([nearest["value"], value]),
    }


def evaluate(plan, high):
    """Both policies use half-up nearest states during deployment."""
    grid = len(plan["next"]) - 1
    bad = np.where(high.reshape(-1, high.shape[-1]), 125.0, 9.0) / 500
    rows = [
        drift.grid_flow({"next": plan["next"], "buy": buy}, bad, grid)
        for buy in plan["buy"]
    ]
    checked = np.stack(rows)
    shape = (2, *high.shape[:-1])
    calls = (0.18 + 0.82 * checked.mean(-1)).reshape(shape)
    miss = ((1 - checked) * bad).mean(-1).reshape(shape)
    return {"calls": calls, "miss": miss, "risk": 0.08 * calls + miss}


def verify(policy, score):
    errors = []
    results = []
    decisions = 0
    high = drift.schedules()
    for grid in GRIDS:
        plan = plans(grid, high.shape[-1])
        for key in ("next", "buy"):
            if not np.array_equal(plan[key], policy[f"{key}{grid}"]):
                raise ValueError(f"Incorrect {key} for grid {grid}")
        want = plan["value"]
        actual = drift.old.read(policy, f"value{grid}", want.shape)
        errors.append(abs(actual - want).max(-1))
        decisions += plan["buy"].size
        results.append(evaluate(plan, high))
    checks = {"valueError": np.stack(errors)}
    for key in ("calls", "miss", "risk"):
        expected = np.stack([row[key] for row in results])
        checks[key + "Error"] = abs(
            drift.old.read(score, key, expected.shape) - expected
        ).max(-1)
    worst = max(x.max() for x in checks.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect grid cost or deployment outcomes")
    return {
        **checks,
        "decisions": np.asarray(decisions),
        "checked": np.asarray(score["risk"].size),
        "maxError": np.asarray(worst),
        "passed": np.asarray(True),
    }


def report():
    policy = io.load(src.DEST, PINS[7048])
    score = io.load(src.file(7049, "score"), PINS[7049])
    return {
        "run": 7050,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7048, 7049)],
        "layout": "Compare both planners against integer Bellman recursions on six grids. Independently propagate half-up nearest states for both planners, every starting regime and every change boundary.",
    }, verify(policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
