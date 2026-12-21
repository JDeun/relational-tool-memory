"""R6379. Rebuild integer weights and binary decision values from truth tables."""

from math import comb

import numpy as np
import rtm_repair_cause_limit as limit
import rtm_repair_cause_mixed as mixed

support = limit.support
PINS = limit.PINS
io = limit.io
DEST = support.file(6379, "confirm")


def boolean(bits, row):
    first, group, inv = row
    values = bits[..., np.flatnonzero(group)]
    if first == 0:
        value = values[..., 0]
    elif first == 1:
        value = values[..., 0] != values[..., 1]
    else:
        value = np.all(values, axis=-1)
    return value ^ inv


def rebuild(c, z, mixed):
    pairs = support.PAIR
    i, j, x, e, k = z["context"].T
    past = np.stack(
        [np.zeros_like(pairs[i]), np.ones_like(pairs[i]), pairs[i], 1 - pairs[i]],
        axis=1,
    )
    truth = []
    mass = []
    answers = []
    for row in zip(c["kind"], c["mask"], c["reverse"], strict=True):
        route = boolean(pairs[j], row)
        record = boolean(past, row)
        weight = np.prod(
            np.where(record == ((x[:, None] >> np.arange(4)) & 1), 9, 1), axis=1
        )
        prior = (3 if row[0] == 0 else 2) if mixed else int(row[0] == 2)
        source = 0
        for r in (1, 4):
            source = source + r**k * (5 - r) ** (4 - k) * np.where(e == route, r, 5 - r)
        truth.append(route)
        mass.append(weight * prior * source * np.array([comb(4, int(v)) for v in k]))
        answers.append(boolean(c["questions"], row))
    np.testing.assert_array_equal(np.array(answers).T, c["answers"])
    np.testing.assert_array_equal(np.array(truth).T, z["target"])
    return np.stack(mass, -1)


def check(c, z, weights):
    # A binary posterior with joint masses a,b has optimal mass
    # (a+b+abs(a-b))/2. For full identity, a binary split adds
    # the best rule opposite the global maximum to that maximum.
    np.testing.assert_array_equal(weights, z["weight"])
    prior = weights.sum(-1)
    top = weights.max(-1)
    mode = weights.argmax(-1)
    output = np.zeros_like(z["utility"])
    balance = (2 * z["target"] - 1) * weights
    for j, bit in enumerate(np.vstack([np.zeros(32, int), c["answers"]])):
        left = balance @ bit
        right = balance.sum(-1) - left
        opposite = bit != bit[mode, None]
        output[0, :, j] = (prior + abs(left) + abs(right)) // 2
        output[1, :, j] = top + (weights * opposite).max(-1)
    np.testing.assert_array_equal(output, z["utility"])
    rows = []
    for i, available in enumerate(limit.ACTION):
        best = output[:, :, available].max(-1)
        choices = z["choices"][i]
        np.testing.assert_array_equal(
            choices, (output == best[..., None]) & np.isin(np.arange(9), available)
        )
        rows.append(best.sum(-1) / prior.sum())
    return np.abs(np.array(rows) - z["rate"][:, :, 0])


def report():
    c = io.load(support.DEST, PINS[6376])
    rows = []
    for n, path in ((6377, limit.DEST), (6378, mixed.DEST)):
        z = io.load(path, PINS[n])
        rows.append(check(c, z, rebuild(c, z, n == 6378)))
    if np.max(rows) > 1e-14:
        raise ArithmeticError("Unmatched objective values")
    return {
        "run": 6379,
        "registration": support.REG,
        "sources": [PINS[n] for n in (6376, 6377, 6378)],
        "layout": "Absolute discrepancy on the two populations by allowed actions and optimum objective. All joint masses and action sets match exactly.",
    }, {"error": np.stack(rows)}


if __name__ == "__main__":
    io.save(DEST, *report())
