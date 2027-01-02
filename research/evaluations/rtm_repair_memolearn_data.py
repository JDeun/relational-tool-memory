"""R7447. Frozen development episodes and independent paired Python operations."""

import numpy as np
import rtm_repair_apimemo_data as prior
from rtm_repair_apimemo_relation import features

io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
REG = "75327e499d89f708d5524cd8a513da59929934ff"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolearn-{label}.json"


DEST = file(7447, "data")


def encode(runs):
    result = np.stack(
        [features(x, y) for x, a, b in runs.reshape(-1, 3) for y in (a, b)]
    )
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1.0, rtol=0, atol=1e-12)
    return result.reshape(32, 3, 2, -1)


def split(old, fresh):
    if set(old["operators"].flat) & set(fresh["operators"].flat):
        raise ValueError("Repeated operation name")
    if set(old["runs"][..., 0].flat) & set(fresh["runs"][..., 0].flat):
        raise ValueError("Repeated input")
    return dict(
        **fresh,
        train=old["runs"],
        trainPhi=encode(old["runs"]),
        testPhi=encode(fresh["runs"]),
    )


def report():
    from rtm_repair_memolearn_numeric import entries as numeric
    from rtm_repair_memolearn_text import entries as text

    old = io.load(prior.DEST, PINS[7435])
    fresh = prior.panel(numeric() + text(), old["general"])
    return {
        "run": 7447,
        "registration": REG,
        "sources": [PINS[7435]],
        "layout": "R7435 train only. Held-out 32 pairs of new named operations with distinct argument strings. Phi axes: item, call, output option, structural coordinates. Each record encoded separately. No operator identifiers in features.",
    }, split(old, fresh)


if __name__ == "__main__":
    io.save(DEST, *report())
