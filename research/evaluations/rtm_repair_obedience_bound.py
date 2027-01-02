"""R6684. Upper bound on expected recovery under a priority-violation budget."""

import numpy as np
import rtm_repair_obedience_replay as prev

io = prev.io
PINS = prev.PINS
LIMIT = np.array([0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0])
DEST = prev.file(6684, "bound")


def solve(target, edge, limits):
    """Greedy boundary with an independently checked dual upper bound."""
    if (
        target.shape != edge.shape
        or not target.size
        or not np.isin(target, [-1, 1]).all()
        or not np.isfinite(edge).all()
        or not np.isfinite(limits).all()
        or min(limits) < 0
        or max(limits) > 1
    ):
        raise ValueError("Invalid constrained objective")
    signed = 0.21375 * target.ravel() * edge.ravel()
    base = 0.61375 + signed.mean()
    benefit = -2 * signed
    gain = np.sort(benefit.clip(min=0))[::-1]
    result = []
    for cap in limits:
        budget = cap * len(gain)
        n = int(budget)
        fraction = budget - n
        price = gain[n] if n < len(gain) else 0.0
        value = base + (gain[:n].sum() + fraction * price) / len(gain)
        upper = base + price * cap + np.maximum(benefit - price, 0).mean()
        used = min(cap, (gain > 0).mean())
        result.append((value, used, price, upper))
    x = np.array(result)
    np.testing.assert_allclose(x[:, 0], x[:, 3], atol=1e-12, rtol=0)
    return x


def report():
    _, pref, edge = prev.inputs()
    cert = np.empty((4, 2, len(LIMIT), 4))
    for c, g in np.ndindex(4, 2):
        cert[c, g] = solve(pref[c, g], edge[c, g], LIMIT)
    np.testing.assert_allclose(
        cert[:, :, -1, 0],
        0.61375 + 0.21375 * abs(edge).mean((-2, -1)),
        atol=1e-12,
        rtol=0,
    )
    return {
        "run": 6684,
        "registration": prev.REG,
        "sources": [PINS[6591], PINS[6596]],
        "conditions": prev.TAKE,
        "layout": "Condition, population, violation budget, then reward, used violation rate, dual price and upper bound. Oracle knows textual priority and counterfactual expectation. Randomization at the last positive increment. A tie is dominated by selecting an action.",
    }, {"limit": LIMIT, "certificate": cert}


if __name__ == "__main__":
    io.save(DEST, *report())
