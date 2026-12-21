"""R7261. Use the new shift only when reliable receipts give opposing projections."""

import numpy as np
import rtm_repair_queryshift_policy as p
import rtm_repair_writevalue_policy as original

src, io, PINS = p.src, p.io, p.PINS
REG = "7f03b052d8d3141eb4b4d211885d869d008d068f"
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-shiftconflict-{label}.json"


DEST = file(7261, "policy")


def decide(route, state, confidence, d, part):
    if (
        d.shape != (4, 128)
        or part.shape != (4, 128, 2, 2)
        or not (abs(d) <= 1).all()
        or not (abs(part) <= 1).all()
    ):
        raise ValueError(
            "Bounded relation and two projections for each displayed order required"
        )
    pair = (part[:, :, 0] - part[:, :, 1]) / 2
    opposite = (pair.min(-1) < -EPS) & (pair.max(-1) > EPS)
    s, c = original.dev.paths(route, state, confidence)
    if not ((c >= -EPS) & (c <= 1 + EPS)).all():
        raise ValueError("Confidence not in unit interval")
    use = opposite & (abs(d) >= 0.5 - EPS)
    return use[s, np.arange(128)] & (c >= 0.75 - EPS)


def inputs():
    index = io.load(src.DEST, PINS[7252])["index"]
    history = io.load(original.DEST, PINS[7234])
    state = io.load(p.old.DEST, PINS[7231])["stopState"][..., 1, :]
    return index, state, history


def report():
    index, state, history = inputs()
    flags = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7253 + j, name), PINS[7253 + j])
        flags.append(
            decide(
                index[:, :2],
                state,
                history["confidence"],
                raw["drop"][1:5],
                raw["part"][1:5],
            )
        )
    return {
        "run": 7261,
        "registration": REG,
        "sources": [PINS[n] for n in (7231, 7234, 7252, 7253, 7254)],
        "layout": "Trigger by model, calibration count, initial receipt, first input, first error, second error and ticket. Otherwise keep R7234. Only pre-write information is used.",
    }, {"trigger": np.stack(flags), "original": history["mode"][0]}


if __name__ == "__main__":
    io.save(DEST, *report())
