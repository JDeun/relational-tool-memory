"""R7430. Replay eight exact responses, respecting the supplied operation key."""

import numpy as np
import rtm_repair_apicheck_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "7969d2ba2a65c776f805562419711eebeaf9d04c1bba8a6409a3c141efbb2f65"
COMMIT = "b5ad036576b33cbbf26400d4069696d1f78bed04"
DEST = p.file(7430, "score")


def scoring(y, lang, rates):
    means = y.mean((2, 3))
    by_language = np.stack([y[:, :, lang == i, :].mean(2) for i in (0, 1)], axis=2)
    g = means[..., 1] - means[..., 3]
    useful = (
        (g >= 0.02 - 1e-12)
        & (means[..., 1] > means[..., 2])
        & (by_language[..., 1] > by_language[..., 3]).all(2)
    )
    unique = (
        useful[:, 0]
        & (means[:, 0, 1] - means[:, 1, 1] >= 0.01 - 1e-12)
        & (g[:, 0] > g[:, 1])
    )
    noisy = 0.5 + (2 * rates[:, None, None, None] - 1) * (means - 0.5)
    return {
        "mean": means,
        "language": by_language,
        "gain": g,
        "useful": useful,
        "internal": unique,
        "noisy": noisy,
    }


def evaluate(z, route, calls, rates):
    event, key = z["event"], z["key"]
    idx = route[64::2][event]
    pair = idx[..., 0] - 8
    chosen = key ^ idx[..., 2]
    # An actual return identifies one and only one of the two displayed outputs.
    if (calls[:, 2] == calls[:, 3]).any():
        raise ValueError("Identical returns")
    reply = calls[pair, 2 + chosen]
    label = np.where(reply == calls[pair, 2], 1, -1)
    score = 0.5 + 0.5 * z["votes"] * label
    oracle = p.choose(score, z["tie"])
    for k in ["low", "high"]:
        if not (z[k].sum(-1) == 8).all():
            raise ValueError("Budget mismatch")
    y = np.stack(
        [
            score,
            np.where(z["low"], 1, score),
            np.where(z["high"], 1, score),
            0.75 * score + 0.25,
            np.where(oracle, 1, score),
        ],
        -1,
    )
    return {"scores": y, **scoring(y, idx[..., 1], rates)}


def inputs():
    if LOCK != PINS[7429]:
        raise ValueError("Unfrozen allocation")
    import rtm_repair_conflictaudit_policy as c

    d = io.load(src.DEST, PINS[7411])
    rates = io.load(c.file(7418, "score"), PINS[7418])["primary"][[0, 3]]
    return io.load(p.DEST, LOCK), d["route"], d["calls"], rates


def report():
    return {
        "run": 7430,
        "registration": p.REG,
        "sources": [PINS[i] for i in (7411, 7418, 7429)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Backbone, copy/text, batch, item, decision: no executions, low eight, high eight, uniform eight in expectation, label-dependent upper bound. Noisy adds key reliability conflict-first and fixed source as leading axis. Exact responses follow the supplied key.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
