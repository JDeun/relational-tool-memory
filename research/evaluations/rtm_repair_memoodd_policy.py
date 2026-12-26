"""R7635. Freeze the odd-in-both edit contrast and paired-display votes."""

import numpy as np
import rtm_repair_memojoin_policy as prior
import rtm_repair_memoodd_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7635, "policy")
METHODS = (
    "internal four signs",
    "joint",
    "additive",
    "interaction",
    "external four signs",
    "internal edit dot",
    "bilinear",
    "position",
    "old",
    "normalized internal four signs",
    "normalized external four signs",
)


def contrast(x):
    """Project out all terms unchanged by flipping either of the two edits."""
    pp, pm, mp, mm = np.moveaxis(np.asarray(x, dtype=np.float64), 2, 0)
    return ((pp + mm) - (pm + mp)) / 4


def readings(r):
    logits, dot = r["logits"], r["dot"]
    if (
        logits.shape != (4, 4, 4, 512, 2)
        or dot.shape != (4, 512)
        or not np.isfinite(logits).all()
        or not np.isfinite(dot).all()
    ):
        raise ValueError("Expected four worlds, modes and edit signs")
    # The right edit already carries the answer orientation. Pair adjacent
    # presentations of A and B exactly as in R7626, including the dot score.
    result = contrast(logits)
    paired = prior.gap(result.reshape(4, 4, 256, 2, 2)).transpose(2, 0, 1)
    dot = np.asarray(dot, dtype=np.float64)
    direct = prior.gap(np.stack((dot, -dot), -1).reshape(4, 256, 2, 2)).T
    return np.concatenate((paired, direct[..., None]), -1).reshape(32, 8, 4, 5)


def policy(x, raw):
    before = x["vote"]
    if (
        len(raw) != 2
        or before.shape != (2, 32, 8, 4, 14)
        or before.dtype.kind != "i"
        or not np.isin(before, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected two captures and the original signed votes")
    margins = np.stack([readings(r) for r in raw])
    if not np.isfinite(margins).all():
        raise ValueError("Invalid preference")
    new = prior.choose(margins)
    vote = np.concatenate(
        (
            new[..., :1],
            before[..., [0, 1, 8]],
            new[..., [1, 4]],
            before[..., 3:6],
            new[..., 2:4],
        ),
        axis=-1,
    ).astype(np.int8)
    return {"vote": vote, "margins": margins}


def report():
    x = io.load(prior.DEST, PINS[7626])
    raw = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7633)
    ]
    return {
        "run": 7635,
        "registration": REG,
        "sources": [PINS[n] for n in (7626, 7633, 7634)],
        "methods": METHODS,
        "layout": "Votes by model, task, context, world and method. New paired margins in internal, external, normalized internal, normalized external, edit dot order. Positive means matching indices.",
    }, policy(x, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
