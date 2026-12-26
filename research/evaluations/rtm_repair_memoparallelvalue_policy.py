"""R7927. Value of older audits under known degrees of source persistence."""

import numpy as np
import rtm_repair_memoparalleldecay_policy as parent
from rtm_repair_memofieldaudit_policy import law

io, PINS, src = parent.io, parent.PINS, parent.src
REG = "13c21297d2417a6eea9f450cb07e2069256c4472"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoparallelvalue-{label}.json"
    )


DEST = file(7927, "policy")
RHO = np.array([0, 0.5, 1])
NAMES = ("independent", "mixture", "persistent", "recent", "pooled")


def route(paired, estimate, cost):
    e, f = paired.reshape(-1, 2).T
    u = e[:, None, None]
    v = f[:, None, None]
    w = estimate.reshape(3, 45).T[None, :, :]
    a, b = cost
    # Compare three posterior expected losses. Resolve a tie with
    # skipping first, then split equally between tied replacements.
    use = a * np.minimum(u, v) + b * w < a * u + b * v - 1e-14
    choose = np.where(u > v + 1e-14, 1.0, np.where(u < v - 1e-14, 0.0, 0.5))
    return np.stack((~use, use * choose, use * (1 - choose)), -1)


def policy(d):
    rates, old, current, cost = (d[k] for k in ("rates", "old", "current", "cost"))
    np.testing.assert_array_equal(rates, parent.RATES)
    np.testing.assert_array_equal(old, np.repeat(parent.GRID, 5))
    np.testing.assert_array_equal(current, np.tile(parent.GRID, 5))
    np.testing.assert_array_equal(cost, np.array([17, 70]) / 256)
    rho = RHO[:, None]
    prior = (1 - rho) / 25 + rho * (old == current) / 5
    # For the original sources, the shared latent class is a rate pair.
    original = np.einsum("ia,ja->ija", law(12, rates[:, 0]), law(12, rates[:, 1]))
    paired = (original @ rates) / original.sum(2, keepdims=True)
    history = np.einsum("ub,vb->uvb", law(8, old), law(4, current))
    weights = prior[:, None, None, :] * history
    estimate = (weights @ current) / weights.sum(-1)
    np.testing.assert_allclose(
        estimate[0], np.tile(estimate[0, 0], (9, 1)), rtol=0, atol=1e-14
    )
    total = np.add.outer(np.arange(9), np.arange(5))
    for k in range(13):
        if np.ptp(estimate[2, total == k]) > 1e-14:
            raise ArithmeticError("Inconsistent pooled mean")
    tickets = route(paired, estimate, cost)
    mass = np.einsum(
        "ia,jb,ijrk->abrk",
        original.reshape(169, 5),
        history.reshape(45, 25),
        tickets,
        optimize=True,
    )
    action = np.zeros((5, 25, 5, 3, 2))
    action[:, :, :3, 0, 0] = mass[..., 0]
    action[:, :, :3, 1, 1] = mass[..., 1]
    action[:, :, :3, 2, 0] = mass[..., 2]
    action[:, :, 3:] = d["action"][:, :, 1:3]
    np.testing.assert_allclose(action.sum((-1, -2)), 1, rtol=0, atol=1e-12)
    return {
        "rates": rates,
        "old": old,
        "current": current,
        "cost": cost,
        "prior": prior,
        "paired": paired,
        "estimate": estimate,
        "action": action,
    }


def report():
    return {
        "run": 7927,
        "registration": REG,
        "sources": [PINS[7924]],
        "policies": NAMES,
        "layout": "Uniform original rate pairs. Recheck persistence 0, 1/2, 1 or an independent redraw. First three rules use known grid priors, last two are R7924 reference rules.",
    }, policy(io.load(parent.DEST, PINS[7924]))


if __name__ == "__main__":
    io.save(DEST, *report())
