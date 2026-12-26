"""R7334. Compare equal-cost target pairs and trusted references."""

import numpy as np
import rtm_repair_monitorfit_score as previous
import rtm_repair_twinprobe_policy as p

io, PINS = p.io, p.PINS
LOCK = "5da08bf367767c2c91a434f658c45052e71216e747785400f82f1ed38b483b93"
COMMIT = "ba8d2109eea545db799859ab4b81ffca94e1b7fd"
DEST = p.file(7334, "score")
SOURCES = (*previous.SOURCES, 7331, 7333)


def evaluate(index, raw, state, env):
    rates, law = p.law(env)
    q, e = env.T
    start = np.repeat(((1 - q) / 3)[:, None], 4, 1)
    start[:, 0] = q
    error = np.stack([1 - e, e], 1)
    weights = np.einsum("ec,ew,eb,et->ecwbt", law, start, error, error)
    return {"law": law, "rates": rates, **previous.votes(index, raw, state, weights)}


def summarize(a, ref):
    fixed = np.stack([ref[:, :, 0, :, 2], a[:, :, 1, :, 2], a[:, :, 2, :, 2]], -1)
    delta = a[:, :, 0, :, 2, None] - fixed
    return {"delta": delta, "trust": previous.gain(delta), **previous.direct(a)}


def report():
    if PINS[7333] != LOCK:
        raise ValueError("Changed choices")
    x = io.load(p.DEST, LOCK)
    ref = io.load(previous.DEST, PINS[7331])["accuracy"]
    out = evaluate(*previous.panels(), x["state"], p.p.ENV)
    return {
        "run": 7334,
        "registration": p.REG,
        "sources": [PINS[n] for n in SOURCES],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Axes as R7331 with five policies. Compare paired posterior with calibrated 16+16, then uniform and fixed 32-target alternatives. Last two environments excluded.",
    }, {**out, **summarize(out["accuracy"], ref)}


if __name__ == "__main__":
    io.save(DEST, *report())
