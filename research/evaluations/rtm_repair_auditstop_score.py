"""R7424. Evaluate frozen policies at the four unseen interior copy rates."""

import numpy as np
import rtm_repair_auditstop_policy as p

io, PINS = p.io, p.PINS
LOCK = "9eec0591bb42fa75fd93cfda1720fcd513c05f0a024f775a6be714303d51a786"
COMMIT = "1a1efc5ba00671fcf70aa7139c5a5909cd539c3e"
DEST = p.file(7424, "score")
GRID = np.arange(1, 8, 2) / 8


def options(row, f, i):
    d, m, _, n, _ = row

    def fixed(x, y):
        return 1 if m < x else 2 if n < y else 0

    return (
        *f["actions"][i],
        fixed(*f["schedules"][d]),
        fixed(min(3, d), max(0, 3 - d)),
        0,
    )


def evaluate(f, grid):
    if f["cost"].item() != p.COST:
        raise ValueError("Changed check cost")
    rates = np.asarray(grid)
    if rates.ndim != 1 or len(rates) == 0 or not np.all((rates >= 0) & (rates <= 1)):
        raise ValueError("Invalid copy rates")
    a = np.array([0.3325, 0.0325]) / 0.365
    match = np.stack(
        [
            (1 - rates[:, None]) * (0.1 + 0.8 * a),
            np.broadcast_to(
                rates[:, None] + (1 - rates[:, None]) * (0.1 + 0.8 * 0.6175 / 0.635),
                (len(rates), 2),
            ),
        ]
    )
    rows = list(map(tuple, f["states"]))
    pos = {r: i for i, r in enumerate(rows)}
    reach = np.zeros((len(rows), 5, len(rates), 2))
    for d in range(15):
        reach[pos[(d, 0, 0, 0, 0)]] = p.old.binom(14, d, 0.365)
    mass = np.zeros((5, len(rates), 2, 5))
    keep = np.zeros_like(mass[..., 0])
    agreement = np.zeros_like(keep)
    for i, row in enumerate(rows):
        _, m, _, n, _ = row
        for method, action in enumerate(options(row, f, i)):
            value = reach[i, method]
            if not value.any():
                continue
            if action == 0:
                mass[method, :, :, m + n] += value
                keep[method] += f["keep"][i] * value
                agreement[method] += n * value
            else:
                for hit in range(2):
                    next_i = pos[p.step(row, action, hit)]
                    prob = match[action - 1]
                    reach[next_i, method] += value * (prob if hit else 1 - prob)
    np.testing.assert_allclose(mass.sum(-1), 1, rtol=0, atol=1e-12)
    accuracy = 0.6175 + 0.365 * (a * keep + (1 - a) * (1 - keep))
    cost = 0.365 * (mass @ np.arange(5))
    utility = accuracy - p.COST * cost
    diff = utility.mean(2)[0] - utility.mean(2)[[2, 1]]
    return {
        "accuracy": accuracy,
        "uses": cost,
        "net": utility,
        "distribution": mass,
        "keep": keep,
        "agreement": 0.365 * agreement,
        "gain": diff,
        "benefit": np.array(
            [
                diff[0].mean() >= 0.002 - 1e-12 and diff[0].min() >= -0.01 - 1e-12,
                diff[1].mean() >= 0.001 - 1e-12,
            ]
        ),
    }


def report():
    if LOCK != PINS[7423]:
        raise ValueError("Changed stopping rule")
    return {
        "run": 7424,
        "registration": p.REG,
        "sources": [LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Full, conflict-first with stopping, best precommitted schedule, fixed three conditional on target conflict, no audits. Grid by reliability environment. Accuracy, agreement-check count, uses and net unconditional per target. Distribution and keep conditional on conflict. Net gaps against static and conflict-first.",
    }, {"grid": GRID, **evaluate(io.load(p.DEST, LOCK), GRID)}


if __name__ == "__main__":
    io.save(DEST, *report())
