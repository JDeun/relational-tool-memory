"""R7936. Balance regret across the two endpoints of unknown audit persistence."""

import numpy as np
import rtm_repair_memoparallelvalue_policy as parent
from rtm_repair_memofieldaudit_policy import law

io, PINS, src = parent.io, parent.PINS, parent.src
REG = "f7339038f10ad93dc0a3009a5e99675ad202b0e8"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopersistregret-{label}.json"
    )


DEST = file(7936, "policy")
NAMES = (*parent.NAMES[:3], "minimax")


def balance(gain):
    """Each row is weighted benefit of checking at each endpoint."""
    if gain.ndim != 2 or gain.shape[1] != 2 or not np.isfinite(gain).all():
        raise ValueError("Expected two endpoint gains")
    # Start optimal at endpoint zero. Switch each disagreement at the
    # prior mass where the weighted benefit changes sign. Switching a
    # state decreases the difference in regrets by |g0|+|g1|.
    choice = (gain > 0).astype(float)
    free = np.where(choice[:, 0] != choice[:, 1])[0]
    use = choice[:, 0].copy()
    if not len(free):
        return use, 0.5
    cost = np.abs(gain[free])
    total = cost.sum(1)
    pivot = cost[:, 0] / total
    order = np.argsort(pivot, kind="stable")
    target = cost[:, 1].sum()
    if target == 0:
        return use, 0.0
    cumulative = np.cumsum(total[order])
    k = min(len(order) - 1, np.searchsorted(cumulative, target))
    previous = cumulative[k - 1] if k else 0.0
    chance = np.clip((target - previous) / total[order[k]], 0, 1)
    moved = free[order[:k]]
    use[moved] = choice[moved, 1]
    j = free[order[k]]
    use[j] = (1 - chance) * choice[j, 0] + chance * choice[j, 1]
    return use, pivot[order[k]]


def policy(d):
    a, b = d["cost"]
    e, f = d["paired"].reshape(-1, 2).T
    forecast = d["estimate"][[0, 2]].reshape(2, 45)
    original = np.einsum(
        "ia,ja->aij", law(12, d["rates"][:, 0]), law(12, d["rates"][:, 1])
    ).reshape(5, 169)
    after = np.einsum("ub,vb->buv", law(8, d["old"]), law(4, d["current"])).reshape(
        25, 45
    )
    prob = original.mean(0)[:, None, None] * (d["prior"][[0, 2]] @ after).T
    gain = prob * (
        a * np.maximum(e - f, 0)[:, None, None] + b * (f[:, None, None] - forecast.T)
    )
    call, rho = balance(gain.reshape(-1, 2))
    call = call.reshape(169, 45)
    first = np.where(e > f + 1e-14, 1.0, np.where(e < f - 1e-14, 0.0, 0.5))[:, None]
    weights = np.stack((1 - call, call * first, call * (1 - first)), -1)
    mass = np.einsum("ai,bj,ijk->abk", original, after, weights, optimize=True)
    action = d["action"][:, :, :4].copy()
    action[:, :, 3] = 0
    for k, (slot, swap) in enumerate([(0, 0), (1, 1), (2, 0)]):
        action[:, :, 3, slot, swap] = mass[:, :, k]
    np.testing.assert_allclose(action.sum((-1, -2)), 1, rtol=0, atol=1e-12)
    return dict(
        **{k: d[k] for k in ("rates", "old", "current", "cost", "prior")},
        action=action,
        weights=weights,
        rho=np.asarray(rho),
    )


def report():
    return {
        "run": 7936,
        "registration": REG,
        "sources": [PINS[7927]],
        "policies": NAMES,
        "layout": "Assumed persistence 0, half, 1 and minimax. Weights index original audit counts, recheck counts and skip, recheck earlier, recheck later. Rho is the endpoint mixture giving a lower bound on regret.",
    }, policy(io.load(parent.DEST, PINS[7927]))


if __name__ == "__main__":
    io.save(DEST, *report())
