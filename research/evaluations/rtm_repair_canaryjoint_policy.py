"""R6939. Match both explicit signs, then change only the evidence write."""

import numpy as np
import rtm_repair_canary_data as src
import rtm_repair_canary_layer as layer
import rtm_repair_canary_policy as base
from rtm_repair_slotread_policy import vote

io, PINS = src.io, src.PINS
REG = "f7850fb4ee852b9b1f2d30b8451e16132a1865bf"
METHODS = ("both", "remove_third", "reverse_third")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-canaryjoint-{label}.json"


DEST = file(6939, "policy")


def predict(run, data):
    params = layer.fit(run["cueTrain"], data["train"], data["mean"], True)
    # The explicit features are keyed to the original receipt throughout.
    # Swapping the hidden row affects only the internal path.
    paired = run["cue"]
    hidden = (paired, layer.expand(run["inside"]), paired[np.arange(len(paired)) ^ 1])
    return np.stack([base.unpack(layer.apply(x, params, True)) for x in hidden]), params


def report():
    data = io.load(src.DEST, PINS[6933])
    result = [
        predict(io.load(src.file(n, name), PINS[n]), data)
        for n, name in enumerate(src.MODELS, 6934)
    ]
    score = np.stack([x for x, _ in result])
    if not np.isfinite(score).all() or score.shape != (2, 3, 2, 2, 2, 64, 2):
        raise ValueError("Invalid matched scores")
    fitted = {
        f"{m}{key}": v
        for m, (_, params) in zip(src.MODELS, result, strict=True)
        for key, v in zip(("Center", "Scale", "Weight"), params, strict=True)
    }
    return {
        "run": 6939,
        "registration": REG,
        "sources": [PINS[n] for n in (6933, 6934, 6935)],
        "methods": METHODS,
        "layout": "Same observed signs at the explicit head across the three methods. The internal signal is correct, absent or reversed. Same axes as R6936.",
    }, {"score": score, "choice": vote(score), **fitted}


if __name__ == "__main__":
    io.save(DEST, *report())
