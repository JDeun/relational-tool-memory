"""R8798. Original and independent episodes for the one-outstanding rule."""

import numpy as np
import rtm_repair_memodayspare_data as prior

REG = "14bf44370aba86544b11399eb1275bdddbe9ad39"
io, PINS, ARMS = prior.io, prior.PINS, prior.ARMS
NAMES = ("data", "policy", "observe", "score", "verify")
SETS = (prior.SEEDS, range(879801, 879897))


def file(n, label):
    if n not in range(8798, 8803) or NAMES[n - 8798] != label:
        raise ValueError("Invalid pending study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypending-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8798]), PINS[n])


def pack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def row(mapping, index):
    return {k: v[index] for k, v in mapping.items()}


def generate(index):
    return pack([prior.generate(index, seeds=seeds) for seeds in SETS])


def report():
    inputs = generate(0)
    for k, v in prior.read(8790).items():
        np.testing.assert_array_equal(inputs[k][0], v)
    return {
        "run": 8798,
        "registration": REG,
        "sources": [PINS[8790]],
        "seeds": [list(s) for s in SETS],
        "layout": "Original replay and independent replication. Only past receipts, version change and tie ranks.",
    }, inputs


if __name__ == "__main__":
    io.save(file(8798, "data"), *report())
