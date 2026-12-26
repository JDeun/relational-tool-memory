"""R8464. Causal streams with one-step delayed, account-local feedback."""

import sqlite3

import numpy as np
import rtm_repair_memomatrix_data as data

io, PINS, MODELS = data.io, data.PINS, data.MODELS
REG = "1c0c47725de809e0db5501c85476ca169824330b"
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8464, 8470) or label != NAMES[n - 8464]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytune-{label}.json"


def read(n):
    if n not in range(8464, 8470):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8464]), PINS[n])


TRAIN = (846401, 256, 64, 1 / 8, 0.1, 0.9)
TEST = (846403, 128, 64, 0.05, 0.05, 0.95)
FIELDS = ("a", "h", "item", "korean", "probes", "receipts", "previous")


def panel(d):
    return {k: d[k] for k in FIELDS}


def attenuation(c):
    return np.maximum(0, (32 * c - 1) / (30 * c + 1))


def report():
    import rtm_repair_memodaypair_data as base
    from rtm_repair_memodayalarm_gate import gates
    from rtm_repair_memodayflow_store import collect

    train = collect(*TRAIN, training=True)
    training_gate = attenuation(gates(train, TRAIN[2]))
    if set(train) != {*FIELDS, "label"}:
        raise AssertionError("Unexpected training data")
    test = collect(*TEST)
    if set(test) != set(FIELDS):
        raise ValueError("Unexpected account field")
    c = gates(test, TEST[2])
    gate = attenuation(c)
    if not np.all((gate >= 0) & (gate <= 1)):
        raise ValueError("Out-of-range attenuation")
    first = np.arange(len(c)) % TEST[2] < TEST[2] // 2
    prefix = gates({k: v[first] for k, v in test.items()}, TEST[2] // 2)
    np.testing.assert_allclose(prefix, c[first], rtol=0, atol=1e-12)
    from rtm_repair_memodayflow_bayes import estimate

    plausible = estimate(test, TEST[2], 1 / 32, 0.1, 0.9)["static"] > 0
    old = test["previous"]
    alternatives = (old[:, None] + np.arange(1, 5)) % 4
    legal = np.take_along_axis(np.roll(plausible, 1, axis=0), alternatives, axis=1)
    wrong_day = np.where(old < 0, -1, alternatives[np.arange(len(c)), legal.argmax(1)])
    if not np.any(old != wrong_day):
        raise AssertionError("No feasible erroneous record")
    corrupt = {**test, "previous": wrong_day}
    wrong = attenuation(gates(corrupt, TEST[2]))
    corrupt["previous"] = test["previous"].copy()
    restored = attenuation(gates(corrupt, TEST[2]))
    np.testing.assert_array_equal(restored, gate)
    source = base.read(8383)
    return {
        "run": 8464,
        "registration": REG,
        "sources": [PINS[8383]],
        "sqlite": sqlite3.sqlite_version,
        "seeds": [846401, 846402, 846403, 846404],
        "train": TRAIN,
        "test": TEST,
        "assumed": [1 / 32, 0.1, 0.9],
        "layout": "Two probes per order. Delayed confirmations, train-law posterior switch probability and current attenuation. Only training rows have aligned delivery labels. No regimes.",
    }, {
        **{"train_" + k: v for k, v in train.items()},
        "train_gate": training_gate,
        **test,
        "posterior": c,
        "gate": gate,
        "wrongGate": wrong,
        "wrongPrevious": wrong_day,
        "prompts": source["prompts"],
        "general": source["general"],
    }


if __name__ == "__main__":
    io.save(file(8464, "data"), *report())
