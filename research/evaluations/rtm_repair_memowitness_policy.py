"""R7999. Decide which observation agrees with a simpler shared expression."""

from ast import literal_eval

import numpy as np
import rtm_repair_memofixedmix_data as data
from rtm_repair_memocalc_feature import matches
from rtm_repair_memofixedmix_policy import pair, sign

io, PINS = data.io, data.PINS
REG = "d52b223992a20e0522767d6a7e59000c44f199d5"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowitness-{label}.json"


DEST = file(7999, "policy")
METHODS = (
    "witness",
    "audit",
    "reverse",
    "always",
    "retain",
    "external",
    "constant",
    "wide",
    "statewide",
    "disabled",
    "ridge",
    "audit ridge",
    "drop joint",
)


def compare(runs):
    if runs.ndim != 3 or runs.shape[1:] != (3, 3):
        raise ValueError("Expected two observations and a question")
    rank = np.full((len(runs), 2, 2, 2), 3, dtype=np.int8)
    for n, rows in enumerate(runs[:, :2]):
        obs = [[matches(literal_eval(x), int(v)) for v in vs] for x, *vs in rows]
        for h, b in np.ndindex(2, 2):
            for level, (left, right) in enumerate(
                zip(obs[0][h], obs[1][b], strict=True)
            ):
                if not left.isdisjoint(right):
                    rank[n, 0, h, b] = rank[n, 1, b, h] = level
                    break
    return np.stack([np.sign(rank - np.flip(rank, axis=j)) for j in (2, 3)], -1)


def decisions(witness):
    if not np.isin(witness, [-1, 0, 1]).all():
        raise ValueError("Invalid witness")
    audit = np.broadcast_to(np.array([False, False, True]), (*witness.shape, 3))
    return np.stack(
        [
            np.where(witness[..., None] == 0, audit, witness[..., None] > 0),
            audit,
            np.where(witness[..., None] == 0, audit, witness[..., None] < 0),
        ],
        -1,
    )


def endpoints(z):
    # slot, trust, tool, order, first and second version, old/fresh, reader
    return (
        pair(z["endpoint"])
        .reshape(2, 3, 64, 2, 2, 2, 2, 10)
        .transpose(1, 2, 3, 4, 5, 0, 6, 7)
    )


def votes(ep, ridge, choice):
    left, right = ep[..., 0, :], ep[..., 1, :]
    o = np.concatenate((left, ridge[..., None]), -1)
    alt = np.stack([np.flip(ridge[..., s], axis=3 + s) for s in range(2)], -1)
    f = np.concatenate((right, alt[..., None]), -1)
    read = [0, 0, 0, 0, 0, 1, 2, 5, 6, 7, 10, 10, 8]
    which = choice[..., [0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]].copy()
    which[..., 3] = True
    which[..., 4] = False
    changed = np.where(which, f[..., None, read], o[..., None, read])
    return sign(o[..., 0, :][..., read]), sign(changed)


def report():
    d = io.load(data.DEST, PINS[7993])
    w = compare(d["runs"])
    choice = decisions(w)
    prior = io.load(data.original.file(7984, "policy"), PINS[7984])
    results = []
    for j, name in enumerate(data.MODELS):
        ep = endpoints(io.load(data.file(7994 + j, name), PINS[7994 + j]))
        ridge = prior["margins"][j, ..., 8]
        b, c = votes(ep, np.repeat(ridge[..., None], 2, -1), choice)
        np.testing.assert_array_equal(
            b, np.take(prior["vote"][j], [0, 0, 0, 0, 0, 1, 2, 5, 6, 7, 8, 8, 16], -1)
        )
        results.append((b, c))
    base, flip = [np.stack(v) for v in zip(*results, strict=True)]
    return {
        "run": 7999,
        "registration": REG,
        "sources": [PINS[n] for n in (7984, 7993, 7994, 7995)],
        "methods": METHODS,
        "layout": "No target in expression comparison. Witness -1 keeps, +1 updates, 0 uses audit. Base and flipped versions, R7997 profile and fresh-audit bins.",
    }, {"witness": w, "choice": choice, "base": base, "flip": flip}


if __name__ == "__main__":
    io.save(DEST, *report())
