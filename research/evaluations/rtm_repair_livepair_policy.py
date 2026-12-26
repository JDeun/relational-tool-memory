"""R6985. Allocate at most eight observations to live and archived controls."""

from itertools import product

import numpy as np
import rtm_repair_anchorage_policy as past

io, PINS = past.io, past.PINS
REG = "6d215735ad7250b06f51cb860d3d7001f585adc2"
RULES = ("free", "history", "fresh", "mixed", "bothFresh", "earlier", "none")
COSTS = np.array([2, 2, 2, 2, 4, 4])
OBS = np.array(list(product((-1, 0, 1), repeat=6)), dtype=int)
ALL = np.array(list(product((-1, 0, 1, 2), repeat=6)), dtype=int)
NODES = ALL[(ALL != 2) @ COSTS <= 8]
INDEX = {tuple(node): i for i, node in enumerate(NODES)}


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-livepair-{label}.json"


DEST = file(6985, "policy")


def likelihood(x, error):
    count = (x != 0).sum(-1)
    active = (4 / 7) ** count * (3 / 7) ** (x.shape[1] - count)
    return active * np.stack([past.trust.likelihood(x, s, error, 0) for s in (1, -1)])


def prior():
    old = OBS[:, :4]
    weight = (
        0.6 * past.prior(old)
        + 0.1 * likelihood(old * [-1, -1, -1, 1], 0.1)
        + 0.1 * likelihood(old, 1.0)
    )
    return weight * likelihood(OBS[:, 4:], 0.05)


def solve(cost=past.COST):
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Invalid fee")
    mass = prior()
    compat = np.all((NODES[:, None] == 2) | (NODES[:, None] == OBS[None]), axis=-1)
    marginal = compat @ mass.T
    total = marginal.sum(1)
    if (total <= 0).any() or not np.allclose(marginal[-1], 0.5):
        raise ValueError("Invalid prior")
    prob = marginal[:, 0] / total
    value = np.tile(prob * (1 - prob), (3, 1))
    action = np.full(value.shape, -1, dtype=np.int8)
    for k, row in enumerate(NODES):
        remaining = 8 - COSTS[row != 2].sum()
        for j in np.flatnonzero((row == 2) & (COSTS <= remaining))[::-1]:
            child = np.tile(row, (3, 1))
            child[:, j] = [-1, 0, 1]
            ids = [INDEX[tuple(r)] for r in child]
            future = cost * COSTS[j] + value[:, ids] @ (total[ids] / total[k])
            update = (future < value[:, k] - 1e-12) & np.array([True, j < 4, j >= 4])
            value[update, k] = future[update]
            action[update, k] = j
    return value, action, 2 * prob - 1


def paths(earlier):
    value, action, posterior = solve()
    h = np.zeros((7, len(OBS)))
    sequence = np.full((7, len(OBS), 4), -1, dtype=np.int8)
    sequence[3, :, :3] = [3, 2, 5]
    sequence[4, :, :2] = [5, 4]
    np.testing.assert_array_equal(OBS[:, :4], np.repeat(earlier["obs"], 9, axis=0))
    sequence[5] = np.repeat(earlier["sequence"][0], 9, axis=0)
    h[5] = np.repeat(earlier["h"][0], 9)
    for i, row in enumerate(OBS):
        for rule in range(5):
            k = len(NODES) - 1
            for step in range(4):
                seq = sequence[rule, i]
                if rule < 3:
                    seq[step] = action[rule, k]
                j = seq[step]
                if j < 0:
                    break
                node = NODES[k].copy()
                if node[j] != 2:
                    raise ValueError("Repeated pair")
                node[j] = row[j]
                k = INDEX[tuple(node)]
            h[rule, i] = posterior[k]
    return {
        "obs": OBS,
        "nodes": NODES,
        "action": action,
        "value": value,
        "h": h.round(14),
        "sequence": sequence,
    }


def report():
    old = io.load(past.DEST, PINS[6982])
    out = paths(old)
    grid = np.unique(np.r_[out["h"].ravel(), -1, 0, 1])
    anchor = io.load(past.trust.old.DEST, PINS[6970])
    first = past.trust.decode(anchor, grid)
    second = np.stack(
        [
            past.keyed.predictions(io.load(past.keyed.src.file(n, m), PINS[n]), grid)[0]
            for n, m in enumerate(past.keyed.src.MODELS, 6977)
        ]
    )
    choice = np.concatenate([first, second], axis=1)
    a, b, c = np.intersect1d(grid, old["grid"], return_indices=True)
    if len(a) < 3:
        raise ValueError("Missing reference grid")
    np.testing.assert_array_equal(choice[:, :, b], old["choice"][:, :, c])
    out.update(grid=grid, choice=choice)
    return {
        "run": 6985,
        "registration": REG,
        "sources": [PINS[n] for n in (6970, 6977, 6978, 6982)],
        "rules": RULES,
        "methods": past.METHODS,
        "costs": COSTS.tolist(),
        "fee": past.COST,
        "layout": "Old pairs 0..3 in time order and new pairs 4,5. Unknown=2. Action -1 stops. Nodes are reachable within budget. Value and next action for free, old-only and live-only. Histories and votes as R6982.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
