"""R7683. One display per decision, with or without the frozen base margin."""

import numpy as np
import rtm_repair_memosymmetry_data as src

io, PINS = src.io, src.PINS
REG = "4c8b5f4149208af32a56fa60c19488528050fc6c"
METHODS = (
    "joint",
    "difference",
    "interaction",
    "additive",
    "rotate",
    "rotate difference",
    "fixed",
    "fixed difference",
    "off",
    "external difference",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodisplay-{label}.json"


DEST = file(7683, "policy")


def gap(x):
    a, b = np.moveaxis(x.astype(np.float64), -1, 0)
    return a - b


def choices(r):
    if (
        r["logits"].shape != (4, 8, 1024, 2)
        or r["off"].shape != (1024, 2)
        or r["fixedLogits"].shape != (4, 1024, 2)
    ):
        raise ValueError("Missing display")
    joint, left, right, external, _, _, _, rotate = gap(r["logits"]).transpose(1, 0, 2)
    base = np.broadcast_to(gap(r["off"]), joint.shape)
    fixed = gap(r["fixedLogits"])
    margin = np.stack(
        [
            joint,
            joint - base,
            joint - left - right + base,
            left + right - 2 * base,
            rotate,
            rotate - base,
            fixed,
            fixed - base,
            base,
            external - base,
        ],
        -1,
    )
    if not np.isfinite(margin).all():
        raise ValueError("Nonfinite preference")
    return margin


def policy(raw):
    if len(raw) != 2:
        raise ValueError("Expected two models")
    margins = np.stack([choices(r) for r in raw])
    vote = np.where(abs(margins) <= 1.0e-12, 0, np.sign(margins)).astype(np.int8)
    return {"margins": margins, "vote": vote}


def report():
    raw = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7672)
    ]
    return {
        "run": 7683,
        "registration": REG,
        "sources": [PINS[7672], PINS[7673]],
        "methods": METHODS,
        "layout": "A minus B by model, world, individual display and decoder. No decisions aggregate across displays.",
    }, policy(raw)


if __name__ == "__main__":
    io.save(DEST, *report())
