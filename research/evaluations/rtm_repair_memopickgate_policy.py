"""R7849. Freeze channel preferences and alternative decisions before reveal."""

import numpy as np
import rtm_repair_memopick_data as src

io, PINS = src.io, src.PINS
REG = "9e3dc4fc3685e44c475690caa843f4dbd7691f69"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopickgate-{label}.json"


DEST = file(7849, "policy")


def policy(raw, z):
    gate = np.stack([r["gate"][..., 0, :].astype(float).mean(-2) for r in raw])
    if gate.shape != (2, 64, 2, 2, 2, 3) or not ((gate >= 0) & (gate <= 1)).all():
        raise ValueError("Invalid gate")
    np.testing.assert_allclose(gate.sum(-1), 1, rtol=0, atol=2e-6)
    gate /= gate.sum(-1, keepdims=True)
    hard = gate == gate.max(-1, keepdims=True)
    v = z["vote"][..., 5:8]
    if v.shape != gate.shape or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid fixed-channel answers")
    extra = np.stack(
        [(v * w).sum(-1) for w in (hard / hard.sum(-1, keepdims=True), gate)], -1
    )
    return {"gate": gate, "extra": extra}


def report():
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7841)]
    return {
        "run": 7849,
        "registration": REG,
        "sources": [PINS[n] for n in (7841, 7842, 7843)],
        "layout": "Mean weights across displays. Hard argmax (ties split) and sampling weighted votes from fixed paths.",
    }, policy(raw, io.load(src.file(7843, "policy"), PINS[7843]))


if __name__ == "__main__":
    io.save(DEST, *report())
