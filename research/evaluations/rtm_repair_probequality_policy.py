"""R6961. Freeze paired interventions under independent delivery errors."""

import numpy as np
import rtm_repair_agepairs_policy as age
import rtm_repair_probequality_law as src

io, PINS = src.io, src.PINS
DEST = src.file(6961, "policy")


def histories(sizes=src.SIZES):
    return np.array(
        [
            (a, b, m - a - b)
            for m in sizes
            for a in range(m + 1)
            for b in range(m + 1 - a)
        ],
        dtype=int,
    )


def likelihood(counts, pattern):
    if (
        counts.ndim != 2
        or counts.shape[1] != 3
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
    ):
        raise ValueError("Negative or missing history counts")
    if (
        pattern.shape[-1] != 3
        or not np.isfinite(pattern).all()
        or (pattern < 0).any()
        or not np.allclose(pattern.sum(-1), 1, rtol=0, atol=1e-14)
    ):
        raise ValueError("Not a pair distribution")
    return (pattern[..., None, :] ** counts).prod(-1)


def infer(counts, pattern):
    # Only A and B are in the fitted prior. C is held out.
    a, b = likelihood(counts, pattern[:2])
    if ((a + b) <= 0).any():
        raise ValueError("Unreachable history")
    return b / (a + b)


def readers():
    prior = io.load(age.flip.DEST, PINS[6954])
    plain = io.load(age.flip.data.file(6951, "policy"), PINS[6951])
    return tuple(
        np.concatenate([prior[k][:, [0, 6]], plain[k][:, [8, 9, 10, 11]]], axis=1)
        for k in ("sign", "route")
    )


def report():
    law = io.load(src.DEST, PINS[6960])
    counts = histories()
    post = infer(counts, law["pattern"])
    prob = np.r_[post.ravel(), 0.0, 1.0]
    effects = law["effect"]
    theta = effects[0] + prob * (effects[1] - effects[0])
    # age.decide takes s. Here s_eff exactly induces the required
    # conditional mean theta, not a claim that s=t's observed rate.
    bits, route = readers()
    choice = age.decide(bits, route, (1 - theta) / 2)
    p = np.stack([0.5 + theta / 2, 0.5 - theta / 5], axis=-1)
    mu = np.stack([0.5 + 0.3 * p, 0.5 - 4 * p / 3], axis=-1)
    return {
        "run": 6961,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6951, 6954, 6960)],
        "methods": age.METHODS,
        "designs": src.DESIGNS,
        "sizes": src.SIZES,
        "layout": "Posterior P(B) by design and history under A/B. Decisions by model, reader, flattened design/history with A,B references appended, order, strong side, polarity, ticket, delivered sign. Target-known reference by forecast, delivered sign, strong/weak.",
    }, {
        "counts": counts,
        "post": post,
        "theta": theta,
        "choice": choice,
        "target": age.flip.read.vote(mu),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
