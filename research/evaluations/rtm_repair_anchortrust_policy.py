"""R6973. Freeze sequential control reads before exposing the error regimes."""

from itertools import product

import numpy as np
import rtm_repair_anchorway_policy as old

io, PINS = old.io, old.PINS
REG = "d38e02fa4d57ddc77784c96ab4554e88cecd9e4b"
RULES = (
    "adaptive95",
    "neutral",
    "first",
    "adaptive95_hard",
    "majority",
    "full",
    "recent",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-anchortrust-{label}.json"


DEST = file(6973, "policy")


def likelihood(obs, path, error, common):
    """Conditional on which controls fired. Silence provides no path information."""
    if (
        path not in (-1, 1)
        or not 0 <= error <= 1
        or not 0 <= common <= 1
        or not np.isin(obs, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid error model")
    a = (obs == path).sum(-1)
    b = (obs == -path).sum(-1)
    local = (1 - error) ** a * error**b
    shared = (1 - error) * (b == 0) + error * (a == 0)
    return (1 - common) * local + common * shared


def belief(obs):
    pos, neg = (likelihood(obs, path, 0.1, 0.25) for path in (1, -1))
    return (pos - neg) / (pos + neg)


def freeze(obs):
    if obs.ndim != 2 or obs.shape[1] != 4 or not np.isin(obs, [-1, 0, 1]).all():
        raise ValueError("Four signed control responses required")
    idx = np.arange(len(obs))
    prefix = np.stack([belief(obs[:, :i]) for i in range(1, 5)], axis=1)
    cross = abs(prefix) >= 0.9
    stop = np.where(cross.any(1), cross.argmax(1), 3)
    any_hit = np.where(obs.any(1), (obs != 0).argmax(1), 3)
    adaptive = prefix[idx, stop]
    h = np.stack(
        [
            adaptive,
            np.zeros(len(obs)),
            obs[idx, any_hit],
            np.sign(adaptive),
            np.sign(obs.sum(1)),
            prefix[:, -1],
            belief(obs[:, 2:]),
        ]
    )
    stops = np.full(h.shape, 4, dtype=int)
    stops[0] = stops[3] = stop + 1
    stops[1] = 0
    stops[2] = any_hit + 1
    return h, stops


def decode(table, grid):
    if grid.ndim != 1 or not np.isfinite(grid).all() or (abs(grid) > 1).any():
        raise ValueError("Not a posterior mean")
    d = old.read.layer.rows(64)[:, 0]
    index = old.read.base.unpack(np.arange(1024)).astype(int)
    actions = []
    for value in grid:
        k = 1 + int(np.sign(value))
        score = old.judge(table["sign"][:, :, k], table["route"][:, :, k], d, value)
        choice = old.read.vote(score[..., index])
        # Methods 5–7 never consume calibration.
        choice[:, 5:8] = table["choice"][:, 5:8, 1]
        if value in (-1, 0, 1):
            np.testing.assert_array_equal(choice, table["choice"][:, :, k])
        actions.append(choice)
    return np.stack(actions, axis=2)


def report():
    obs = np.array(list(product((-1, 0, 1), repeat=4)), dtype=np.int8)
    h, stop = freeze(obs)
    grid = np.unique(h)
    table = io.load(old.DEST, PINS[6970])
    return {
        "run": 6973,
        "registration": REG,
        "sources": [PINS[6970]],
        "rules": RULES,
        "methods": old.src.METHODS,
        "layout": "Observation + is cache. Signed posterior and pairs used by rule and observation. Decisions as R6970 with grid replacing orientation. Frozen 10% error with 25% chance of shared label corruption.",
    }, {"obs": obs, "h": h, "stop": stop, "grid": grid, "choice": decode(table, grid)}


if __name__ == "__main__":
    io.save(DEST, *report())
