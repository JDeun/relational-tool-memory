"""R7273. Choose signed memory support from each record's own posterior."""

import numpy as np
import rtm_repair_reweigh_data as src
import rtm_repair_softread_policy as prev
from rtm_repair_reweigh_check import read
from rtm_repair_reweigh_tools import execute

io, PINS, REG = src.io, src.PINS, src.REG
old = prev.use.old
H = old.H
EPS = 1e-12
DEST = src.file(7273, "policy")
SOURCES = (7126, 7159, 7270, 7271, 7272)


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
    low = c.min(-1)
    high = c.max(-1)
    keep = c.argmax(-1)
    single = (low < 0.75 - EPS) & (high - low >= 0.15 - EPS)
    use = np.where(high < 0.60 - EPS, 0, np.where(single, 2 + keep, 1)).astype(np.int8)
    both = 5 + state
    hold = both * (use == 1)

    def selected(k):
        neg = np.take_along_axis(sign, k[..., None], -1)[..., 0] < 0
        return np.where(use >= 2, 9 + 2 * k + neg, hold)

    stages = np.stack(
        (
            selected(keep),
            np.zeros_like(state),
            1 + state,
            both,
            selected(1 - keep),
            hold,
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
    d, _, case, _ = read(data, x["hidden"])
    d = d[:13].copy()
    d[0] = 0
    e = (case[:13, :, 0] - case[:13, :, 1]) * (1 - abs(d)) / 2
    off = prev.gain.base.margin(x["logits"][0])
    g, h = np.array(prev.gain.PAIRS).T
    grid = off[:, None] + d[..., None] * g + e[..., None] * h
    pure = d + e
    pure[0] = off
    internal = prev.gain.base.margin(x["logits"][:13])
    raw = np.concatenate([internal[..., None], grid, pure[..., None]], axis=-1)
    return prev.gain.base.vote(raw).astype(np.int8)


def checks(data, x):
    logits = x["logits"].astype(float)
    if logits.shape != (17, 128, 2, 2) or x["ordinaryError"].shape != (24,):
        raise ValueError("Missing physical controls")
    errors = []
    changes = []
    for i, j in ((5, 13), (9, 15)):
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
            *changes,
            np.count_nonzero(x["ordinaryFirst"] != x["ordinaryLast"]),
        ]
    )


def inputs():
    data = io.load(src.DEST, PINS[7270])
    alpha = io.load(old.orientation.fit.DEST, PINS[7126])["alpha"]
    est = io.load(old.cal.DEST, PINS[7159])["estimate"]
    raws = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7271)]
    return data, alpha, est, raws


def report():
    data, alpha, est, raws = inputs()
    physical = np.stack([checks(data, x) for x in raws])
    return {
        "run": 7273,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "pairs": prev.gain.PAIRS,
        "layout": "Use 0 off, 1 both, 2 first, 3 second. Stage columns selected, off, relation, fusion, swap, bypass single. Raw columns model, 81 neutral direct gains and pure direct. Only observed signs enter inference.",
    }, {
        **inspect(data, alpha, est),
        "raw": np.stack([bank(data, x) for x in raws]),
        "checks": physical,
        "passed": (physical[:, :5] <= 0.002).all(1) & (physical[:, 5:] == 0).all(1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
