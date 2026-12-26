"""R9047. Independent histories for the full-replacement test."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS
from rtm_repair_memodaysignshift_data import RATES, observe, stack, structure

REG = "ad01506f082127d189218430190aebb11578d5f9"
NAMES = ("data", "fit", "policy", "score", "verify")
ARMS = ("reset", "adapt", "recent", "none", "bayes", "frozen")


def file(n, label):
    if n not in range(9047, 9052) or NAMES[n - 9047] != label:
        raise ValueError("Unexpected stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaysignreset-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9047]), PINS[n])


def seed(j):
    if not 0 <= j < 48:
        raise ValueError("Unknown episode")
    return 90470000 + 1000 * j


def collect():
    history = []
    recent = []
    test = []
    for j in range(48):
        base = seed(j)
        history.append(observe(384, base + 10, RATES[0], structure(base, 0), False))
        for r, rates in enumerate(RATES):
            offset = base + 100 * (r + 1)
            rel = structure(base, r)
            recent.append(observe(96, offset + 10, rates, rel, False))
            test.append(observe(128, offset + 12, rates, rel, True))
    out = stack(history)
    for prefix, rows in (("new_", recent), ("test_", test)):
        for k, v in stack(rows).items():
            out[prefix + k] = v.reshape(48, 4, *v.shape[1:]).swapaxes(0, 1)
    return {k: np.asarray(v, dtype=np.int8) for k, v in out.items()}


def report():
    return {
        "run": 9047,
        "registration": REG,
        "sources": [],
        "seed": 90470000,
        "layout": "Disjoint history, intervention and evaluation streams for 48 hidden graphs under four transition laws. No hidden graph or labels in observations.",
    }, collect()


if __name__ == "__main__":
    io.save(file(9047, "data"), *report())
