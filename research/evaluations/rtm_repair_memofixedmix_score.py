"""R7997. Measure changes induced by mixing at the last MLP instead of logits."""

import numpy as np
import rtm_repair_memofixedmix_policy as p
from rtm_repair_memofixedmix_integrate import integrate
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "b98c66fccc59ab0c3c8464e48143654b41eb7bb297a64a23b09610fe3996497b"
COMMIT = "b26acf7fb7f4696bbe6ecaaf5d5190995e153143"
DEST = src.file(7997, "score")


def controls(raw):
    x = np.stack([z["control"] for z in raw])
    if x.shape != (2, 2, 3, 3, 2, 120, 4) or not np.isfinite(x).all():
        raise ValueError("Invalid preservation sample")
    off, kl, base, top = np.moveaxis(x, -1, 0)
    delta = kl.mean(-1)
    changed = (top != base).mean(-1)
    passed = ((off == 0).all(-1) & (delta <= 0.02) & (changed <= 0.05)).all(
        (1, 2, 3, 4)
    )
    return {"kl": delta, "tokenChanged": changed, "preserved": passed}


def evaluate(x, raw):
    y = integrate(x["base"], x["flip"])
    y.update(controls(raw))
    groups = y["groups"]
    fields = groups.mean(2)
    diff = fields[:, :, :1] - fields[:, :, 1:]
    rate = y["changed"].mean((1, 2))
    if (abs(groups - groups[..., :1]) > y["changed"] + 1e-12).any():
        raise ArithmeticError("Vote bound exceeded")
    prob = np.concatenate(
        [
            adjusted(diff[:, :, part])
            for part in (slice(0, 5), slice(5, 13), slice(13, 14))
        ],
        -1,
    )
    gain = diff.mean(1)
    guard = (groups[:, :, 3, 0] - groups[:, :, 3, 5]).mean(1)
    promote = (
        ((gain[:, :5] >= 0.005) & (prob[:, :5] <= 0.05)).all(1)
        & (guard >= -0.01)
        & y["preserved"]
    )
    internal = promote & ((gain[:, 5:13] >= 0.02) & (prob[:, 5:13] <= 0.05)).all(1)
    return {
        **y,
        "summary": fields.mean(1),
        "gain": gain,
        "adjusted": prob,
        "switch": rate,
        "guard": guard,
        "promote": promote,
        "internal": internal,
        "impossible": rate[:, 1] + 1e-12 < 0.005,
    }


def report():
    if PINS[7996] != LOCK:
        raise ValueError("Frozen readout changed")
    x = io.load(p.DEST, LOCK)
    raw = [
        io.load(src.file(7994 + j, m), PINS[7994 + j]) for j, m in enumerate(src.MODELS)
    ]
    return {
        "run": 7997,
        "registration": src.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (7994, 7995, 7996)],
        "methods": p.NAMES,
        "layout": "Model, field, check error, method. Changes relative to mixing the internal write. Holm across both models in families of 10, 16 and 2. Impossible applies solely to the 0.005 contrast with the logit mixture on this panel.",
    }, evaluate(x, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
