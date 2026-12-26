"""R9092. Coupled common and idiosyncratic changes on the same old connections."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytenantflip_data as prev
from rtm_prefix_locks import PINS

REG = "7db237fc4f1ab0edb64c04fedb095240e86a4430"
NAMES = ("data", "fit", "policy", "score", "verify")
RATES = (0.25, 0.125, 0.375)
ARMS = ("adaptive", "all", "own", "confirmOnce", "past", "direct", "erased")


def file(n, label):
    if n not in range(9092, 9097) or label != NAMES[n - 9092]:
        raise ValueError("Unexpected stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydoublecheck-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9092]), PINS[n])


def clusters(fingerprints):
    items = list(dict.fromkeys(map(int, fingerprints)))
    if len(items) != 8 or any(
        np.count_nonzero(fingerprints == key) != 8 for key in items
    ):
        raise ValueError("Expected 8 complete historical signatures")
    return np.stack([np.flatnonzero(fingerprints == key) for key in items])


def world(seed):
    rng = np.random.default_rng(seed)
    keys = rng.choice(65536, size=8, replace=False)
    fingerprints = keys[rng.permutation(64) // 8]
    groups = clusters(fingerprints)
    change = np.zeros((3, 2, 64), int)
    sample = rng.random(64)
    for h, p in enumerate(RATES):
        individual = (sample < p).astype(int)
        change[h, 1] = individual
        change[h, 0, groups] = individual[groups[:, 0], None]
    return {"groups": groups, "fingerprints": fingerprints, "change": change}


def report():
    previous = prev.read(9078)
    past = (previous["direction"][0, 0] > 0).astype(int)
    rows = [world(9092000 + i) for i in range(256)]
    return {
        "run": 9092,
        "registration": REG,
        "seed": 9092000,
        "sources": [PINS[9078]],
        "rates": RATES,
        "layout": "256 fresh layouts, three rates coupled by shared uniforms, twins sharing one response per group. Site order is independent of current changes.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]} | {"past": past}


if __name__ == "__main__":
    io.save(file(9092, "data"), *report())
