"""R8330. Exact expectation over independent one-query policies."""

import numpy as np
import rtm_repair_memotimemix_policy as p
from rtm_repair_memotimehedge_score import evaluate, observed

io, PINS = p.io, p.PINS
DEST = p.file(8330, "score")
LOCK = "b7013d8029a9917a11c3ae1611d2cae2705b12a2d05a830a269f8696bd34cce6"
COMMIT = "aca587eac35156ea40bbac6b80dcacc0cc38d67c"


def report():
    if PINS[8329] != LOCK:
        raise ValueError("Mixture was not frozen")
    h = io.load(p.DEST, LOCK)
    base = io.load(p.p.p.file(8276, "score"), PINS[8276])
    prev = io.load(p.p.file(8327, "score"), PINS[8327])
    model = io.load(p.p.DEST, PINS[8326])
    reply, branch = observed(h, base)
    first = h["weight"]
    mean = first * branch[..., 0] + (1 - first) * branch[..., 1]
    joint = np.concatenate([mean[..., None], prev["success"]], axis=-1)
    perf = p.p.stack([evaluate(r, base["group"], 832904) for r in joint])
    gain = (h["value"] - model["guarantee"][..., 0]).mean(axis=(1, 2))
    return {
        "run": 8330,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8167, 8272, 8273, 8274, 8276, 8326, 8327, 8329)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Expected successful decisions under precommitted randomization. Each component sees only its own reply. Model gain is separate.",
    }, {
        **perf,
        "reply": reply,
        "branch": branch,
        "gain": gain,
        "mixed": (h["arms"][..., 0] != h["arms"][..., 1]).sum((1, 2)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
