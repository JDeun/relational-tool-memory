"""R8476. Causal streams with one-step delayed, account-local feedback."""

import sqlite3

import numpy as np
import rtm_repair_memomatrix_data as data

io, PINS, MODELS = data.io, data.PINS, data.MODELS
REG = "9aeece3a00060e1614061a4c0bfe04284b2090ac"
NAMES = ("data", "extra", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8476, 8483) or label != NAMES[n - 8476]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaythird-{label}.json"


def read(n):
    if n not in range(8476, 8483):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8476]), PINS[n])


TEST = (847603, 128, 64, 0.05, 0.05, 0.95)
FIELDS = ("a", "h", "item", "korean", "probes", "receipts", "previous")


def panel(d):
    return {k: d[k] for k in FIELDS}


def attenuation(c):
    return np.maximum(0, (32 * c - 1) / (30 * c + 1))


def prepare(spec, run, registration):
    import rtm_repair_memodaypair_data as base
    from rtm_repair_memodayalarm_gate import gates
    from rtm_repair_memodayflow_store import collect

    test = collect(*spec)
    if set(test) != set(FIELDS):
        raise ValueError("Unexpected account field")
    c = gates(test, spec[2])
    gate = attenuation(c)
    if not np.all((gate >= 0) & (gate <= 1)):
        raise ValueError("Out-of-range attenuation")
    first = np.arange(len(c)) % spec[2] < spec[2] // 2
    prefix = gates({k: v[first] for k, v in test.items()}, spec[2] // 2)
    np.testing.assert_allclose(prefix, c[first], rtol=0, atol=1e-12)
    from rtm_repair_memodayflow_bayes import estimate

    plausible = estimate(test, spec[2], 1 / 32, 0.1, 0.9)["static"] > 0
    old = test["previous"]
    alternatives = (old[:, None] + np.arange(1, 5)) % 4
    legal = np.take_along_axis(np.roll(plausible, 1, axis=0), alternatives, axis=1)
    wrong_day = np.where(old < 0, -1, alternatives[np.arange(len(c)), legal.argmax(1)])
    if not np.any(old != wrong_day):
        raise AssertionError("No feasible erroneous record")
    corrupt = {**test, "previous": wrong_day}
    wrong = attenuation(gates(corrupt, spec[2]))
    corrupt["previous"] = test["previous"].copy()
    restored = attenuation(gates(corrupt, spec[2]))
    np.testing.assert_array_equal(restored, gate)
    from rtm_repair_memodaythird_plan import plan

    allocation = plan(test, spec[2])
    from rtm_repair_memodaythird_check import check

    check(test, allocation, spec[2])
    source = base.read(8383)
    return {
        "run": run,
        "registration": registration,
        "sources": [PINS[8383]],
        "sqlite": sqlite3.sqlite_version,
        "seeds": [spec[0], spec[0] + 1],
        "test": spec,
        "assumed": [1 / 32, 0.1, 0.9],
        "layout": "Two probes per order. Delayed confirmations, train-law posterior switch probability and current attenuation. No hidden labels. Prospective third diagnostic SKU and allocation masks: expected gain, uncertainty, rotation. No third receipt.",
    }, {
        **test,
        **allocation,
        "posterior": c,
        "gate": gate,
        "wrongGate": wrong,
        "wrongPrevious": wrong_day,
        "prompts": source["prompts"],
        "general": source["general"],
    }


def report():
    return prepare(TEST, 8476, REG)


if __name__ == "__main__":
    io.save(file(8476, "data"), *report())
