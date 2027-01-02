"""R6982. Pay for one more pair only if the remaining evidence is valuable."""

from itertools import product

import numpy as np
import rtm_repair_anchorkey_policy as keyed
import rtm_repair_anchortrust_policy as trust

io, PINS = trust.io, trust.PINS
REG = "66764ca4f442a4b14b58c18b58b6e2b92e783389"
RULES = ("free", "oldFirst", "newFirst", "all", "recent", "adaptive95", "none")
METHODS = (*trust.old.src.METHODS, *("key_" + k for k in keyed.src.METHODS))
COST = 0.005


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-anchorage-{label}.json"


DEST = file(6982, "policy")
NODES = np.array(list(product((-1, 0, 1, 2), repeat=4)), dtype=int)


def prior(obs):
    # A switch reverses only the oldest two. No response is equally
    # likely under either path and under both mixture components.
    count = (obs != 0).sum(-1)
    fire = (4 / 7) ** count * (3 / 7) ** (4 - count)
    return np.stack(
        [
            0.5
            * fire
            * (
                0.75 * trust.likelihood(obs, s, 0.1, 0.25)
                + 0.25 * trust.likelihood(obs * [-1, -1, 1, 1], s, 0.1, 0)
            )
            for s in (1, -1)
        ]
    )


def solve(obs, cost=COST):
    if (
        not np.array_equal(obs, NODES[(NODES != 2).all(-1)])
        or not np.isfinite(cost)
        or cost < 0
    ):
        raise ValueError("Invalid survey design")
    compat = ((obs[None] == NODES[:, None]) | (NODES[:, None] == 2)).all(-1)
    mass = compat @ prior(obs).T
    marginal = mass.sum(1)
    prob = mass[:, 0] / marginal
    risk = np.broadcast_to(prob * (1 - prob), (3, len(NODES))).copy()
    action = np.full(risk.shape, -1, dtype=np.int8)
    # Replacing an unknown digit (base 4 digit 3) strictly decreases
    # the index. Continuation values have already been calculated.
    for k, node in enumerate(NODES):
        left = np.flatnonzero(node == 2)
        for j in left[::-1]:
            child = k - np.arange(1, 4) * 4 ** (3 - j)
            future = 2 * cost + risk[:, child] @ (marginal[child] / marginal[k])
            allowed = np.array([True, j == left[0], j == left[-1]])
            accept = allowed & (future < risk[:, k] - 1e-12)
            action[accept, k] = j
            risk[accept, k] = future[accept]
    return risk, action, 2 * prob - 1


def trace(obs, old):
    value, action, means = solve(obs)
    sequence = np.full((7, 81, 4), -1, dtype=np.int8)
    h = np.zeros((7, 81))
    for i, row in enumerate(obs):
        for rule in range(5):
            k = 255
            for step in range(4):
                if rule < 3:
                    j = int(action[rule, k])
                elif rule == 3:
                    j = step
                else:
                    j = 3 - step if step < 2 else -1
                if j == -1:
                    break
                if NODES[k, j] != 2:
                    raise ValueError("Repeated control")
                sequence[rule, i, step] = j
                k -= (2 - int(row[j])) * 4 ** (3 - j)
            h[rule, i] = means[k]
        length = old["stop"][0, i]
        sequence[5, i, :length] = np.arange(length)
    h[5] = old["h"][0]
    return {
        "obs": obs,
        "nodes": NODES,
        "value": value,
        "action": action,
        "h": h.round(14),
        "sequence": sequence,
    }


def report():
    old = io.load(trust.DEST, PINS[6973])
    out = trace(old["obs"], old)
    grid = np.unique(np.r_[out["h"].ravel(), -1.0, 0.0, 1.0])
    panel = io.load(trust.old.DEST, PINS[6970])
    origin = trust.decode(panel, grid)
    second = np.stack(
        [
            keyed.predictions(io.load(keyed.src.file(n, m), PINS[n]), grid)[0]
            for n, m in enumerate(keyed.src.MODELS, 6977)
        ]
    )
    # Recover both signed endpoints and neutral behavior, checking
    # against the pre-existing decisions rather than re-fitting them.
    known = io.load(keyed.DEST, PINS[6979])
    np.testing.assert_array_equal(
        second[:, :, np.isin(grid, [-1, 0, 1])],
        known["choice"][:, :, np.isin(known["grid"], [-1, 0, 1])],
    )
    out.update(grid=grid, choice=np.concatenate([origin, second], axis=1))
    return {
        "run": 6982,
        "registration": REG,
        "sources": [PINS[n] for n in (6970, 6973, 6977, 6978, 6979)],
        "methods": METHODS,
        "rules": RULES,
        "cost": COST,
        "layout": "Nodes store four ternary observations with unknown=2. Action -1 stops. Sequence contains distinct pair IDs (0 oldest) and -1 padding. Value and action by optimization constraint and node. Beliefs rounded to 14 places. Choices as R6973 followed by six R6979 readers.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
