"""R7441. Rank stored executions without using the test request or its outcome."""

import numpy as np
import rtm_repair_apimemo_policy as base
from rtm_repair_apimemo_relation import features

io, PINS = base.io, base.PINS
REG = "9e4d239aafe8fd32b94a68c98a6a3cdb07a5329f"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorecheck-{label}.json"


DEST = file(7441, "policy")


def inputs():
    return io.load(base.src.DEST, PINS[7435]), io.load(base.DEST, PINS[7438])


def priority(history):
    if history.shape != (32, 2, 3):
        raise ValueError("Only past and probe executions allowed")
    sim = np.empty((32, 2, 2))
    for i, (a, b) in enumerate(history):
        first = [features(a[0], v) for v in a[1:]]
        second = [features(b[0], v) for v in b[1:]]
        for x, y in np.ndindex(2, 2):
            sim[i, x, y] = np.round(first[x] @ second[y], 12)
    return sim


def dispatch(v):
    if v.shape != (2, 32, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Expected signed paired preferences")
    read = np.empty((2, 32, 2, 2, 2, 3), dtype=np.int8)
    for a, b in np.ndindex(2, 2):
        choice = [4, 1, 15] if a == b else [10, 11, 16]
        read[:, :, :, a, b, :] = np.take(v[:, :, :, b, :], choice, axis=-1)
    return read, np.take(v, [7, 9, 14], axis=-1).astype(np.int8)


def freeze(d, f):
    read, ignore = dispatch(f["votes"])
    grid = (0.05, 0.2, 0.35)
    return {
        "sim": priority(d["runs"][:, :2]),
        "groups": np.arange(32).reshape(4, 8).T,
        "env": np.array([(a, b) for a in grid for b in grid]),
        "bars": np.array([0.05, 0.01, 0.01]),
        "read": read,
        "ignore": ignore,
        "passed": f["passed"],
    }


def report():
    return {
        "run": 7441,
        "registration": REG,
        "sources": [PINS[n] for n in (7435, 7438)],
        "layout": "Cosine between the two observed execution relations (past key, probe key), four-item groups and old/probe error rates. Read indexed only by observed records. Drop old uses only probe. Models, pairs, languages, observed key(s), internal/text/direct.",
    }, freeze(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
