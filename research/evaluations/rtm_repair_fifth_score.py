"""R6318. Exact selection probabilities under a common budget of five probes."""

import numpy as np
import rtm_repair_fifth_world as world

policy = world.policy
io = policy.io
PINS = policy.PINS
DEST = policy.file(6318, "score")


def inclusion(priority, probability):
    """Probability of selection given this item, including same-rank ties."""
    p = np.asarray(probability, dtype=float)
    if (
        p.shape != priority.shape
        or not np.isfinite(priority).all()
        or (p < 0).any()
        or not np.isclose(p.sum(), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Invalid probability or rank")
    _, group = np.unique(priority.ravel(), return_inverse=True)
    group = group.ravel()
    mass = np.bincount(group, weights=p.ravel())
    hi = np.cumsum(mass)
    lo = hi - mass
    # (hi**4-lo**4)/(4*mass) without a small denominator.
    chance = 0.25 * (hi + lo) * (hi * hi + lo * lo)
    row = chance[group].reshape(p.shape)
    if abs((row * p).sum() - 0.25) > 1e-10:
        raise ValueError("Probe budget")
    return row


def states(z, chosen):
    # P(report,link,history,actually chose the higher-risk operation).
    selected = chosen[..., None] == z["high"][:, :, None, :]
    high = np.einsum("nlhw,ehw->enlh", selected, z["law"]) / (48 * 4)
    total = z["law"].sum(-1)[:, None, None, :] / (48 * 4)
    events = z["events"][0, 0]
    joint = (total - high)[..., None, None] * events[0] + high[
        ..., None, None
    ] * events[1]
    mass = joint.sum(-1)
    loss = joint[..., 1] / mass
    # The privileged observer knows whether the checked operation was high
    # risk but cannot see the uninspected result.
    revealed = np.stack([1 - high.sum((1, 2, 3)), high.sum((1, 2, 3))], axis=-1)
    return mass, loss, revealed


def rules(x, i, j, k):
    prob = x["confidence"][i, j, k]
    direct = x["direct"][i, j]
    choice = x["choice"][i, j, k]
    return policy.priorities(
        prob, np.where(choice == 0, direct, 1 - direct), x["conflict"]
    )


def report():
    x = io.load(policy.DEST, PINS[6316])
    z = io.load(world.DEST, PINS[6317])
    prior = io.load(world.old.DEST, PINS[6311])
    shape = x["choice"].shape[:3]
    rates = np.empty((*shape, len(policy.RULES), 3))
    privileged = np.zeros((*shape, 3))
    recheck = np.zeros_like(rates)
    for i, j, k in np.ndindex(shape):
        mass, loss, hidden = states(z, x["choice"][i, j, k])
        priorities = rules(x, i, j, k)
        for e in range(3):
            prob = mass[e]
            baseline = 1 - (prob * loss[e]).sum()
            if abs(baseline - prior["success"][i, j, k, ..., e].mean()) > 1e-11:
                raise ValueError("Different first decisions")
            # The true high-risk choice has remaining error 1/8, otherwise 1/2.
            privileged[i, j, k, e] = (
                baseline
                + (0.5 * (1 - hidden[e, 1] ** 4) + 0.125 * hidden[e, 1] ** 4) / 4
            )
            for n, priority in enumerate(priorities):
                used = prob * inclusion(priority, prob)
                rates[i, j, k, n, e] = baseline + (used * loss[e]).sum()
                recheck[i, j, k, n, e] = 4 * used[..., 1].sum()
    if (rates > privileged[:, :, :, None] + 1e-10).any():
        raise ValueError("Impossible selection")
    return {
        "run": 6318,
        "registration": policy.REG,
        "sources": [PINS[n] for n in (6311, 6316, 6317)],
        "rules": policy.RULES,
        "arms": policy.old.ARMS,
        "layout": "Expected fraction correct by model, seed, first action, priority rule, environment. Recheck is P(first inspected setting changed | selected again). Privileged upper bound omits priority axis.",
    }, {"rates": rates, "privileged": privileged, "recheck": recheck}


if __name__ == "__main__":
    io.save(DEST, *report())
