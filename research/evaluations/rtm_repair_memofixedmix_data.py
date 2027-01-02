"""R7993. Design shared-context interventions on the prior R7981 panel."""

import numpy as np
import rtm_repair_memogatehold_data as original

io, PINS, MODELS, TRUST = original.io, original.PINS, original.MODELS, original.TRUST
REG = "c3f77bbd369a37e980b511992be192eabd249a77"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofixedmix-{label}.json"


DEST = file(7993, "data")


def flips(n):
    rows = np.arange(n * 16).reshape(n, 2, 2, 2, 2)
    return np.stack([np.flip(rows, axis=s + 2).ravel() for s in (0, 1)])


def report():
    d = io.load(original.DEST, PINS[7981])
    idx = flips(64)
    # Sample one complete tool per field, both orders, both displays, all
    # version pairs. Use all trust profiles and blend weights for each.
    rows = np.arange(1024).reshape(16, 4, 16)[np.arange(16), np.arange(16) % 4].ravel()
    if d["testText"].shape != (64, 2, 2, 2, 2) or d["testKey"].shape != (
        64,
        2,
        2,
        2,
        2,
        3,
        19,
    ):
        raise ValueError("Wrong panel shape")
    keep = {
        k: d[k] for k in ("testText", "testKey", "profiles", "general", "runs", "coef")
    }
    return {
        "run": 7993,
        "registration": REG,
        "sources": [PINS[7981]],
        "layout": "R7981 original texts, keys, trust and general prompts. Flip the selected version in the key only. Live tests use one tool per field, all orders, versions and displays.",
    }, {**keep, "flip": idx, "rows": rows}


if __name__ == "__main__":
    io.save(DEST, *report())
