"""R8446. Causal streams with one-step delayed, account-local feedback."""

import sqlite3

import numpy as np
import rtm_repair_memomatrix_data as data

io, PINS, MODELS = data.io, data.PINS, data.MODELS
REG = "1b2e615b957896cbd0822d1c1656795bf5426bbe"
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8446, 8452) or label != NAMES[n - 8446]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayflow-{label}.json"


def read(n):
    if n not in range(8446, 8452):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8446]), PINS[n])


TRAIN = (844601, 256, 32, 1 / 32, 0.1, 0.9)
TEST = (844603, 128, 64, 0.05, 0.05, 0.95)
FIELDS = ("a", "h", "item", "korean", "probes", "receipts", "previous")


def panel(d, train=False):
    if train:
        return {k: d["train_" + k] for k in (*FIELDS, "label")}
    return {k: d[k] for k in FIELDS}


def report():
    import rtm_repair_memodaypair_data as base
    from rtm_repair_memodayflow_store import collect

    train = collect(*TRAIN, training=True)
    test = collect(*TEST)
    if set(train) != {*FIELDS, "label"} or set(test) != set(FIELDS):
        raise ValueError("Unexpected account field")
    for d, params in ((train, TRAIN), (test, TEST)):
        start = np.arange(len(d["h"])) % params[2] == 0
        np.testing.assert_array_equal(start, d["previous"] == -1)
    source = base.read(8383)
    return {
        "run": 8446,
        "registration": REG,
        "sources": [PINS[8383]],
        "sqlite": sqlite3.sqlite_version,
        "seeds": [844601, 844602, 844603, 844604],
        "train": TRAIN,
        "test": TEST,
        "layout": "Independent account streams, stream-major. Previous is the delayed last target, -1 at each stream start. Only training has aligned labels. No hidden regimes or final test targets.",
    }, {
        **test,
        **{"train_" + k: v for k, v in train.items()},
        "prompts": source["prompts"],
        "general": source["general"],
    }


if __name__ == "__main__":
    io.save(file(8446, "data"), *report())
