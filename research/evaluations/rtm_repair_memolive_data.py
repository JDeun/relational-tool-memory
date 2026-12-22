"""R7459. Strip training examples, previous outputs and cached features from a live challenge."""

import numpy as np
import rtm_repair_memolearn_data as prior

io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
REG = "9228eb56cce8e13b10ded0d687de3e09fdefde75"
WEIGHTS = ("encode_weight", "condition_weight", "write_weight")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolive-{label}.json"


DEST = file(7459, "data")


def challenge(d, raw):
    if (
        len(raw) != 2
        or not np.array_equal(d["rows"], list(np.ndindex(32, 2, 2)))
        or len(d["general"]) != 24
    ):
        raise ValueError("Unexpected challenge layout")
    z = {k: d[k] for k in ("runs", "rows", "general")}
    z["assigned"] = np.array([(i, i % 2, i % 2) for i in range(24)], int)
    for name, r in zip(MODELS, raw, strict=True):
        for k in WEIGHTS:
            z[name + "_" + k] = r["internal_" + k]
    return z


def report():
    d = io.load(prior.DEST, PINS[7447])
    raw = [io.load(prior.file(n, m), PINS[n]) for n, m in enumerate(MODELS, 7448)]
    return {
        "run": 7459,
        "registration": REG,
        "sources": [PINS[n] for n in (7447, 7448, 7449)],
        "layout": "Anonymous call strings, ordinary prompts, display layout, deliberate misrouting item/world/display, and only the three learned internal matrices per model.",
    }, challenge(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
