"""R7303. Route a learned hidden-state read through the remaining frozen blocks."""

import numpy as np
import rtm_repair_grounded_data as src
import rtm_repair_softread_policy as prev
from rtm_repair_grounded_check import read
from rtm_repair_grounded_tools import execute

io, PINS, REG = src.io, src.PINS, src.REG
old = prev.use.old
H = old.H
EPS = 1e-12
DEST = src.file(7303, "policy")
SOURCES = (7126, 7159, 7300, 7301, 7302)


def route(prob, state):
    if (
        state.shape != prev.PATH
        or prob.shape != (*state.shape, 4)
        or not np.isin(state, range(4)).all()
        or not (prob >= 0).all()
        or not np.allclose(prob.sum(-1), 1, atol=EPS, rtol=0)
    ):
        raise ValueError("Incomplete posterior")
    # Agreement with the committed signs, independent of the code used for each sign.
    sign = H[state]
    c = (1 + (prob @ H) * sign) / 2
    use = (c.min(-1) >= 0.75 - EPS).astype(np.int8)
    fused = 5 + state
    stages = np.stack(
        (
            fused + 4 * use,
            np.zeros_like(state),
            1 + state,
            fused,
            fused + 8 * use,
            fused + 12 * use,
            fused + 4,
            fused + 4 * (1 - use),
        ),
        -1,
    )
    return c, use, stages.astype(np.int8)


def inspect(data, alpha, est):
    replies, matches = old.cal.responses(data, execute)
    labels = data["receipt"][None] * H[:, np.arange(64) % 2]
    q = old.orientation.infer(data["historyExample"], data["gram"], labels, alpha)
    full = old.states(q, matches, est)
    plans = prev.dev.first.choose(q, est[1], matches, full)
    calls = plans["calls"][..., 1, :]
    state = plans["state"][..., 1, :]
    prob = prev.beliefs(q, est[1], matches, calls, state)
    c, use, stages = route(prob, state)
    return {
        "q": q,
        "replies": replies,
        "matches": matches,
        "calls": calls,
        "state": state,
        "prob": prob,
        "confidence": c,
        "use": use,
        "stages": stages,
    }


def bank(data, x):
    # Compute all direct alternatives from neutral markers only, independently
    # of the logits of every memory intervention.
    neutral = read(data, x["hidden"], x["reader"])
    d = neutral["drop"][:21].copy()
    d[0] = 0

    def aligned(key):
        v = neutral[key][:21, :, :, 0]
        return (v[:, :, 0] - v[:, :, 1]) / 2

    e = aligned("case") * (1 - abs(d))
    off = prev.gain.base.margin(x["logits"][0])
    g, h = np.array(prev.gain.PAIRS).T

    def grid(a, b):
        return off[:, None] + a[..., None] * g + b[..., None] * h

    pure = d + e
    internal = prev.gain.base.margin(x["logits"][:21])
    projected = neutral["learned"][:21].mean(-1)
    m = (projected[:, :, 0] - projected[:, :, 1]) / 2
    r = aligned("extra")
    m[:9] = 0
    r[:9] = 0
    blocks = [grid(d, e), grid(pure, m), grid(pure, r)]
    pure[0] = off
    raw = np.concatenate([internal[..., None], *blocks, pure[..., None]], axis=-1)
    return prev.gain.base.vote(raw).astype(np.int8)


def checks(data, x):
    logits = x["logits"].astype(float)
    if logits.shape != (23, 128, 2, 2) or x["ordinaryError"].shape != (24,):
        raise ValueError("Missing physical controls")
    errors = []
    changes = []
    for i, j in ((9, 21),):
        local = logits[i + (data["index"][:, 0] == 2), np.arange(128)]
        for ref, actual in ((local, logits[j]), (logits[i], logits[j + 1])):
            errors.append(abs(ref - actual).max())

            def vote(v):
                return prev.gain.base.vote(prev.gain.base.margin(v))

            changes.append(np.count_nonzero(vote(ref) != vote(actual)))
    return np.array(
        [
            *errors,
            x["ordinaryError"].max(),
            x["liveError"].max(),
            *changes,
            np.count_nonzero(x["ordinaryFirst"] != x["ordinaryLast"]),
            np.count_nonzero(x["liveFirst"] != x["liveLast"]),
        ]
    )


def inputs():
    data = io.load(src.DEST, PINS[7300])
    alpha = io.load(old.orientation.fit.DEST, PINS[7126])["alpha"]
    est = io.load(old.cal.DEST, PINS[7159])["estimate"]
    raws = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7301)]
    return data, alpha, est, raws


def report():
    data, alpha, est, raws = inputs()
    for name, x in zip(src.MODELS, raws, strict=True):
        np.testing.assert_array_equal(x["reader"], data["reader" + name])
    physical = np.stack([checks(data, x) for x in raws])
    return {
        "run": 7303,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "pairs": prev.gain.PAIRS,
        "layout": "Use 1 allows the middle write. Stage columns selected, off, relation, fusion, reversed, late, unconditional, opposite. Raw columns model, 81 direct gains each for d/e, fusion/learned mean, fusion/residual, plus fusion alone.",
    }, {
        **inspect(data, alpha, est),
        "raw": np.stack([bank(data, x) for x in raws]),
        "checks": physical,
        "passed": (physical[:, :4] <= 0.002).all(1) & (physical[:, 4:] == 0).all(1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
