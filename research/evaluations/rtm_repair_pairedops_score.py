"""R7247. Exact paired sign flips and Holm correction for six primary tests."""

from itertools import product

import numpy as np
import rtm_repair_pairedops_policy as p

io, PINS = p.io, p.PINS
LOCK = "e165d70c86fe80aea43ca4a498dfb9d11e1b0cf00c22beb4396abe2484466fd5"
COMMIT = "6b60b2115ecc8e07c4af7302045ea017b37c26e0"
DEST = p.file(7247, "score")


def holm(prob):
    order = prob.ravel().argsort()
    adjusted = np.empty(prob.size)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(prob.ravel()[order] * np.arange(prob.size, 0, -1))
    )
    return adjusted.reshape(prob.shape)


def evaluate(choice, index):
    if (
        choice.shape != (3, 2, 5, 128)
        or not np.isin(choice, (-1, 0, 1)).all()
        or index.shape != (3, 128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, :, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid panel layout")
    if any(
        not np.array_equal(np.sort(row), np.repeat(np.arange(8), 16))
        for row in index[:, :, 0]
    ):
        raise ValueError("Expected sixteen tickets per operation")
    truth = 1 - 2 * index[:, None, None, :, 2].astype(int)
    points = 1 + choice.astype(int) * truth
    hits = np.einsum("pmrt,ptg->pmrg", points, np.eye(8, dtype=int)[index[:, :, 0]])
    change = hits[:, :, 2:3] - hits[:, :, [1, 3, 4]]
    signs = np.stack(
        [(change > 0).sum(-1), (change == 0).sum(-1), (change < 0).sum(-1)], -1
    )
    flips = np.asarray(list(product((-1, 1), repeat=8)))
    observed = change[2].sum(-1)
    prob = (change[2] @ flips.T >= observed[..., None]).mean(-1)
    adjusted = holm(prob)
    accepted = (observed > 0) & (adjusted <= 0.05)
    return {
        "hit": hits / 2,
        "delta": change / 2,
        "total": hits.sum(-1) / 2,
        "net": change.sum(-1) / 2,
        "signs": signs,
        "pooledTotal": hits.sum((0, 3)) / 2,
        "pooledNet": change.sum((0, 3)) / 2,
        "pooledSigns": signs.sum(0),
        "p": prob,
        "holm": adjusted,
        "accepted": accepted,
        "both": np.asarray(accepted.all()),
    }


def report():
    if PINS[7246] != LOCK:
        raise ValueError("Frozen readers changed")
    choice = io.load(p.DEST, LOCK)["choice"]
    index = np.stack([io.load(src.DEST, PINS[n])["index"] for n, src in p.PANELS])
    return {
        "run": 7247,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7186, 7201, 7225, 7246)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "layout": "Half-credit ties. Differences compare d+ed to d, d-ed and fixed direct. Signs count wins, ties and losses. Only R7225 enters the six one-sided tests. Pooled statistics across 24 operation pairs are descriptive.",
    }, evaluate(choice, index)


if __name__ == "__main__":
    io.save(DEST, *report())
