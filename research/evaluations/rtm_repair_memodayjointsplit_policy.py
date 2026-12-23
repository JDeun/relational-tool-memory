"""R9442. Complete the two-by-two cross of training signal and readout."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayjointread_data as source
from rtm_prefix_locks import PINS
from rtm_repair_memodaymixfit_fit import blend, heads
from rtm_repair_memodayreflect_linear import predict

REG = "3efc1f3a3c05b3a237b413ef5d1211e13a1d6075"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(9442, 9445) or label != NAMES[n - 9442]:
        raise ValueError("Invalid joint split stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayjointsplit-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9442]), PINS[n])


def report():
    saved = source.read(9436)
    previous = source.read(9439)["scores"]
    grid = previous[:, [0, 5, 1, 1, 7]].copy()
    for i in (0, 1):
        raw = source.read(9437 + i)
        x = blend(raw["x"])
        h = raw["combined"][0]
        rows = np.concatenate([x, h - x], axis=-1)
        grid[i, 2] = np.stack(
            [predict(a, heads(saved, i), "blockPair") for a in rows]
        ).reshape(9, 16, 16)
    return {
        "run": 9442,
        "registration": REG,
        "sources": [PINS[k] for k in (9436, 9437, 9438, 9439)],
        "layout": "Backbone, train/read (internal/internal, internal/block, block/internal, block/block, old h), weight, context, item.",
    }, {"grid": grid}


if __name__ == "__main__":
    io.save(file(9442, "policy"), *report())
