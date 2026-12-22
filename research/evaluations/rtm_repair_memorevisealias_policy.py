"""R7879. Index exact equalities of numeric evidence without reading target labels."""

import numpy as np
import rtm_repair_memorevise_data as src

io, PINS = src.io, src.PINS
REG = "cef0d36db6057bcb6074ee69374f0f0d7eba07d2"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorevisealias-{label}.json"


DEST = file(7879, "policy")


def policy(d, z):
    train = d["trainKey"].reshape(1024, 57)
    features = d["testKey"]
    if not np.isfinite(train).all() or not np.isfinite(features).all():
        raise ValueError("Nonfinite evidence")
    known = set(map(tuple, train))
    table = {}
    index = []
    seen = []
    votes = []
    for i, j, t, k in np.ndindex(64, 2, 2, 2):
        key = tuple(features[i, j, t, t, k].ravel())
        index.append(table.setdefault(key, len(table)))
        seen.append(key in known)
        votes.append((1 - 2 * k) * z["vote"][:, i, j, t, t])
    return {
        "index": np.array(index),
        "overlap": np.array(seen),
        "vote": np.stack(votes, 1),
    }


def report():
    return {
        "run": 7879,
        "registration": REG,
        "sources": [PINS[7858], PINS[7861]],
        "layout": "Clean displays in tool, time order, version and display order. First-seen identifiers for equal 57-tuples, development overlap and votes oriented to the display.",
    }, policy(
        io.load(src.DEST, PINS[7858]), io.load(src.file(7861, "policy"), PINS[7861])
    )


if __name__ == "__main__":
    io.save(DEST, *report())
