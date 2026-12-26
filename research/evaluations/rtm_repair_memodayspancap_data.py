"""R9213. Precompute per-policy action sensitivity without looking at truth."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaybundle_data as b  # noqa: F401
import rtm_repair_memodayspan_data as span
from rtm_prefix_locks import PINS
from rtm_repair_memodaywal_route import discover

REG = "6cb71b750728e78447db07a19c828782bf374f97"
NAMES = ("data", "measure", "score", "verify")
ARMS = ("stop8", "always9bundled", "oldTarget", "internalCap", "pooledCap")


def file(n, label):
    if n not in range(9213, 9217) or label != NAMES[n - 9213]:
        raise ValueError("Unknown span cap stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayspancap-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9213]), PINS[n])


def sensitivity(pred):
    if pred.shape != (2, 2, 64, 4) or not np.isin(pred, (0, 1)).all():
        raise ValueError("Expected two response tables for both institutions")
    return 2 * (pred[:, 0] != pred[:, 1]).reshape(2, 32, 8).sum(-1)


def report():
    history = np.empty((64, 31, 32), np.int8)
    weight = np.ones((64, 32), int)
    for i in range(64):
        rng = np.random.default_rng(9214000 + i)
        pos = rng.permutation(32)
        cuts = rng.permutation(np.arange(1, 32))
        history[i] = (pos[None] >= cuts[:, None]) ^ rng.integers(2, size=(31, 1))
        weight[i, np.random.default_rng([921403, i]).permutation(32)[:4]] = 9
    order = np.stack([discover(h) for h in history])
    limit = sensitivity(span.read(9210)["pred"][0, [0, 4]])
    return {
        "run": 9213,
        "registration": REG,
        "sources": [PINS[9210]],
        "seeds": [9214000, 921403],
        "layout": "Public history and demand. Limit is twice the number of pairs whose response changes with source for internal and direct pooled. No assessment labels or current changes.",
    }, {"history": history, "weight": weight, "order": order, "limit": limit}


if __name__ == "__main__":
    io.save(file(9213, "data"), *report())
