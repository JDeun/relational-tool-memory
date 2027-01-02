"""R7047. Exact quantized filtering and batched replay of all change times."""

import numpy as np
import rtm_repair_aliasaudit_verify as old
import rtm_repair_aliasdrift_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(7047, "verify")
GRID = 400
STEPS = 64
DEN = 500 * GRID
CONFLICT = 90 * GRID


def solve(horizon=STEPS, grid=GRID):
    """Use joint event counts, one hazard step and integer half-up rounding."""
    den, conflict = 500 * grid, 90 * grid
    transition = np.empty((grid + 1, 3), int)
    likelihood = []
    for i in range(grid + 1):
        ok = 401 * (grid - i) + 285 * i
        bad = 9 * (grid - i) + 125 * i
        likelihood.append((ok, bad))
        for j, (high, total) in enumerate(((i, grid), (285 * i, ok), (125 * i, bad))):
            # The post-observation high mass is high/total. Predict the next
            # request before rounding, even on a conflict or skipped audit.
            numerator = grid * (total + 62 * high)
            denominator = 64 * total
            transition[i, j] = (2 * numerator + denominator) // (2 * denominator)

    value = np.zeros((horizon + 1, grid + 1))
    buy = np.zeros((horizon, grid + 1), bool)
    # Stored integer costs are 25 times total loss over all future paths.
    future = [0] * (grid + 1)
    power = 1
    for t in reversed(range(horizon)):
        current = []
        for i, (ok, bad) in enumerate(likelihood):
            stay, right, wrong = transition[i]
            skip = den * future[stay] + power * (2 * conflict + 25 * bad)
            inspect = (
                conflict * future[stay]
                + ok * future[right]
                + bad * future[wrong]
                + 2 * den * power
            )
            use = (skip - inspect) * 10**12 > 25 * (ok + bad) * power
            buy[t, i] = use
            current.append(inspect if use else skip)
            value[t, i] = current[-1] / (25 * power * den)
        future = current
        power *= den
    return {"next": transition, "buy": buy, "value": value}


def schedules():
    """True high/low flag for both starting regimes and every split at 0..64."""
    initial, split, time = np.indices((2, STEPS + 1, STEPS))
    return (initial == 1) ^ (time >= split)


def grid_flow(policy, wrong, grid=GRID):
    """Propagate a column per schedule, accumulating colliding quantized states."""
    state = np.zeros((grid + 1, len(wrong)))
    state[grid // 2] = 1
    result = np.empty_like(wrong, dtype=float)
    idle, good, bad = policy["next"].T
    for t, mask in enumerate(policy["buy"]):
        inspected = state * mask[:, None]
        result[:, t] = inspected.sum(0)
        following = np.zeros_like(state)
        np.add.at(following, idle, state - 0.82 * inspected)
        np.add.at(following, good, inspected * (0.82 - wrong[:, t]))
        np.add.at(following, bad, inspected * wrong[:, t])
        state = following
    if abs(state.sum(0) - 1).max() > 1e-12:
        raise ValueError("Lost quantized path mass")
    return result


def count_flow(plan, wrong, block):
    """Batch only buying states. Unseen errors and conflicts leave counts unchanged."""
    width = STEPS + 1
    state = np.zeros((width * width, len(wrong)))
    result = np.empty_like(wrong, dtype=float)
    for t in range(STEPS):
        age = t % block
        if not age:
            state.fill(0)
            state[0] = 1
        # Only counts up to age are possible, including after a block reset.
        ids = np.flatnonzero(np.tril(plan[STEPS - block + age, : age + 1]))
        held = state[ids]
        result[:, t] = held.sum(0)
        state[ids] = 0.18 * held
        state[ids + width] += held * (0.82 - wrong[:, t])
        state[ids + width + 1] += held * wrong[:, t]
    if abs(state.sum(0) - 1).max() > 1e-12:
        raise ValueError("Lost count path mass")
    return result


def replay(policy, plan, high):
    """Return stepwise unconditional costs for any array of regime sequences."""
    wrong = np.where(high.reshape(-1, STEPS), 125.0, 9.0) / 500
    inspected = np.stack(
        [
            grid_flow(policy, wrong),
            count_flow(plan, wrong, 64),
            count_flow(plan, wrong, 16),
            np.ones_like(wrong),
        ],
        axis=1,
    )
    inspected = inspected.reshape(*high.shape[:-1], 4, STEPS)
    calls = 0.18 + 0.82 * inspected
    miss = (1 - inspected) * wrong.reshape(*high.shape[:-1], 1, STEPS)
    return {"calls": calls, "miss": miss, "risk": miss + 0.08 * calls}


def verify(data, frozen, policy, score):
    index = old.previous.tickets(data)
    want = solve()
    for key in ("next", "buy"):
        if not np.array_equal(policy[key], want[key]):
            raise ValueError(f"Incorrect {key} table")
    errors = {
        "valueError": abs(
            old.read(policy, "value", want["value"].shape) - want["value"]
        ).max(1)
    }
    steps = replay(want, old.solve()["buy"], schedules())
    metrics = {key: value.mean(-1) for key, value in steps.items()}
    metrics["rate"] = old.rates(frozen["choice"], index[:, 2], steps["miss"])
    for key, value in metrics.items():
        delta = abs(old.read(score, key, value.shape) - value)
        errors[key + "Error"] = delta.max(-1) if key == "rate" else delta
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect cost, exposure to stale histories or ticket rates")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "decisions": np.asarray(want["buy"].size),
        "checked": np.asarray(metrics["rate"].size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(old.previous.src.DEST, PINS[7036])
    frozen = io.load(old.previous.src.file(7039, "policy"), PINS[7039])
    policy = io.load(src.DEST, PINS[7045])
    score = io.load(src.file(7046, "score"), PINS[7046])
    return {
        "run": 7047,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7036, 7039, 7045, 7046)],
        "layout": "Integer prediction, half-up quantization and exact policy costs on the 401-point grid. Replay both starts and all 65 boundaries with the R7044 count rules and verify average losses and individual ticket outcomes.",
    }, verify(data, frozen, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
