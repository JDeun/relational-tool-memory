"""R6581. Pre-response decisions under symmetric one-bit measurements."""

import numpy as np
import rtm_repair_drift_belief as belief
import rtm_repair_substitute_check as check

stream = check.stream
io = stream.io
PINS = stream.PINS
RULES = (
    "direction",
    "recent",
    "lifetime",
    "nonnegative",
    "flagFlip",
    "flagReplace",
    "flagMix",
    "flagClip",
    "unchanged",
)
FLAGS = slice(4, 8)
DEST = stream.file(6581, "policy")
MODELS = belief.trust.MODELS


def weights(selected, flag, mismatch):
    p = belief.filter_trace(selected, flag)
    bought = np.broadcast_to(selected, mismatch.shape)
    prob = belief.filter_trace(bought, mismatch)
    # Acquisition is exogenous. Reuse the FIFO and lifetime priors without
    # updating with any response from the current request before prediction.
    trace = belief.trust.history(
        np.zeros_like(prob),
        np.zeros_like(selected),
        selected >= 0,
        np.zeros_like(selected, bool),
        selected.clip(0),
        lambda t, rows, j: mismatch.reshape(-1, mismatch.shape[-1])[rows, t],
        True,
    )
    np.testing.assert_array_equal(trace["selected"], bought)
    return np.stack(
        [
            1 - 2 * prob,
            1 - 2 * trace["prior"],
            1 - 2 * trace["lifetime"],
            (1 - 2 * prob).clip(0),
            *[
                np.broadcast_to(a, prob.shape)
                for a in (
                    1 - 2 * p,
                    1 - p,
                    1 - 1.5 * p,
                    (1 - 2 * p).clip(0),
                    np.ones_like(p),
                )
            ],
        ]
    )


def decisions(w, xy, q):
    x, y = np.moveaxis(xy, -1, 0)
    return np.sign(q * x * w[..., 0] - (1 - q) * y * w[..., 1]).astype(np.int8)


def report():
    t = io.load(check.DEST, PINS[6580])
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    model = io.load(belief.trust.DEST, PINS[6536])
    w = weights(t["selected"], t["flag"], t["mismatch"])
    if not np.isfinite(w).all() or abs(w).max() > 1:
        raise ValueError("Invalid reliability")
    xy = v["part"][t["observed"]].sum(-1)
    choices = np.stack([decisions(w, xy, q[t["ticket"]]) for q in model["q"]])
    np.testing.assert_array_equal(choices[:, 0, 0], choices[:, 4, 0])
    return {
        "run": 6581,
        "registration": stream.REG,
        "rules": RULES,
        "models": MODELS,
        "sources": [PINS[i] for i in (6412, 6536, 6580)],
        "layout": "Choice by frozen text reader, rule, scenario, population, path and time. Rules use only their own question and paid replies strictly earlier than the request. Weight by rule, scenario, population, path, time and source. Text reader from R6536 only. No learned write involved.",
    }, {"weight": w, "choice": choices}


if __name__ == "__main__":
    io.save(DEST, *report())
