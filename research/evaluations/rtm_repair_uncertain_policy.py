"""R6894. Fix a rule without access to actual probe accuracies."""

import numpy as np
import rtm_repair_losslimit_policy as budget

io, PINS = budget.io, budget.PINS
REG = "544949f4ea4eca286c44bac882e1b6703216773b"
METHODS = ("original", "scaled", "skipBoundary", "robust")
CAP = 0.01
RADIUS = 0.05


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-uncertain-{label}.json"


DEST = file(6894, "policy")


def design(nominal, original):
    low = nominal - RADIUS
    high = nominal + RADIUS
    if not (1 > high[0] > low[0] > high[1] > low[1] > 0.5) or original.shape != (
        2,
        21,
        4,
    ):
        raise ValueError("Require ordered, separated accuracy intervals")
    _, cost, oppose = budget.schedule(high, 20)
    weights, prices, values = [], [], []
    for weak in (low[1], high[1]):
        gain, _, _ = budget.schedule(np.array([low[0], weak]), 20)
        w, p = budget.allocate(gain, cost, CAP)
        weights.append(w)
        prices.append(p)
        values.append(w @ gain)
    pick = int(np.argmin(values))
    if abs(values[0] - values[1]) < 1e-14:
        pick = 0
    scale = (2 * nominal[1] - 1) / (2 * high[1] - 1)
    candidates = np.stack([w[:, None] * oppose for w in weights])
    rules = np.stack([original[0], original[0] * scale, original[1], candidates[pick]])
    return {
        "flip": rules,
        "scale": np.asarray(scale),
        "pick": np.asarray(pick),
        "corner": np.asarray(values),
        "price": np.asarray(prices),
        "candidates": candidates,
    }


def report():
    saved = io.load(budget.DEST, PINS[6892])
    cases = [
        design(q, saved["flip"][i, 20, 2]) for i, q in enumerate(budget.src.QUALITY)
    ]
    return {
        "run": 6894,
        "registration": REG,
        "sources": [PINS[6892]],
        "nominal": budget.src.QUALITY.tolist(),
        "radius": RADIUS,
        "budget": CAP,
        "methods": METHODS,
        "layout": "Weak override probabilities by nominal panel, method, number of agreements out of 20, and current sign pair. Candidates and dual prices by low/high weak accuracy at lowest strong accuracy. Cost always assumes highest weak accuracy.",
    }, {k: np.stack([x[k] for x in cases]) for k in cases[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
