"""R7321. Update beliefs from the other 15 observed mismatches, omitting this slot."""

import math
from importlib import import_module

import numpy as np
import rtm_repair_breakpoint_policy as base
import rtm_repair_causeuse_policy as old

io, PINS, H = old.io, old.PINS, old.H
REG = "37badcd746349ad5812926df6014afdf1e0b6c17"
SOURCES = (7126, *base.IDS)
LEVELS = np.array([0.25, 0.5, 0.7, 0.95])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-peercheck-{label}.json"


DEST = file(7321, "policy")


def fit():
    k = np.arange(16)
    mismatch = 0.2 + 0.4 * (1 - LEVELS[:, None])
    law = (
        np.array([math.comb(15, int(i)) for i in k])
        * mismatch**k
        * (1 - mismatch) ** (15 - k)
    )
    mean = (LEVELS @ law) / law.sum(0)
    return law, mean


def decisions(q, matches, mean):
    if (
        q.shape != (4, 16)
        or not ((q >= 0) & (q <= 1)).all()
        or matches.shape != (4, 2, 2, 16)
        or not np.isin(matches, (-1, 1)).all()
        or mean.shape != (16,)
        or not ((mean > 0) & (mean < 1)).all()
    ):
        raise ValueError("Expected probabilities and one observed sign")
    rates = np.column_stack([mean, np.full(16, 0.7), np.broadcast_to(LEVELS, (16, 4))])
    prior = np.repeat(((1 - rates) / 3)[..., None], 4, -1)
    prior[..., 0] = rates
    state = np.empty((16, 4, 2, 2, 16, 8), np.int8)
    for w, v, b in np.ndindex(4, 2, 2):
        visible = matches[w, v, b]
        trust = np.stack([q[w], q[w], 1 - q[w], 1 - q[w]], 1)
        weights = trust * np.where(H[:, v] == visible[:, None], 0.8, 0.2)
        post = weights[None, :, None] * prior[:, None]
        keep = (post @ (H > 0)) / post.sum(-1, keepdims=True)
        edits = np.ones((16, 16, 8, 2), np.int8)
        edits[:, :, [0, 1, 4, 5, 6, 7]] = np.where(keep >= 0.5 - 1e-12, 1, -1)
        edits[:, :, 3, v] = visible
        changed = edits * H[w]
        state[:, w, v, b] = (changed[..., None, :] == H).all(-1).argmax(-1)
    return state


def report():
    alpha = io.load(old.orientation.fit.DEST, PINS[7126])["alpha"]
    law, mean = fit()
    rows = []
    for (_, src), data in zip(base.PANELS, base.load_data(), strict=True):
        execute = import_module(src.__name__.removesuffix("_data") + "_tools").execute
        response, matches = old.cal.responses(data, execute)
        marks = data["receipt"][None] * H[:, np.arange(64) % 2]
        q = old.orientation.infer(data["historyExample"], data["gram"], marks, alpha)
        rows.append((response, matches, q, decisions(q, matches, mean)))
    return {
        "run": 7321,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "levels": LEVELS.tolist(),
        "layout": "One check per slot. State by panel, other mismatch count, initial orientation, checked input, check error, slot, action. Peer, fixed .7, trust, observed only, four fixed settings.",
    }, {
        "law": law,
        "mean": mean,
        **{
            k: np.stack(y)
            for k, y in zip(
                ("response", "matches", "q", "state"),
                zip(*rows, strict=True),
                strict=True,
            )
        },
    }


if __name__ == "__main__":
    io.save(DEST, *report())
