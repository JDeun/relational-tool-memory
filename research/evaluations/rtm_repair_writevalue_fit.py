"""R7234 development only. Fit write benefits using the two previously scored panels."""

import json
from pathlib import Path

import numpy as np
import rtm_repair_gainpair_policy as gain
import rtm_repair_repeatstop_policy as second
import rtm_repair_stopaudit_policy as first
import rtm_repair_useagain_policy as use

io, PINS, cal = gain.io, gain.PINS, first.old.cal
DEVELOPMENT = (7159, 7160, 7186, 7187, 7188, 7192, 7195, 7201, 7202, 7203, 7207, 7210)
WEIGHTS = Path(__file__).with_name("rtm_repair_writevalue_weights.json")
EPS = 1e-12


def probabilities(mass):
    if (
        mass.shape != (5, 5, 17)
        or (mass < 0).any()
        or not np.allclose(mass.sum(-1), 1, rtol=0, atol=EPS)
    ):
        raise ValueError("Invalid calibration mass")
    p = np.array([0.8, 0.2])
    c = np.arange(5)[:, None, None] / 4
    error = (1 - c) * np.outer(p, p) + c * np.diag(p)
    return np.einsum(
        "ck,cbt,w,v->kwvbt", mass[0] / 5, error, [0.7, 0.1, 0.1, 0.1], [0.5, 0.5]
    )


def design(d, a, C):
    if (
        d.shape != a.shape
        or d.shape != C.shape
        or not ((abs(d) <= 1) & (abs(a) <= 1) & (C >= -EPS) & (C <= 1 + EPS)).all()
    ):
        raise ValueError("Invalid pre-write signals")
    e = a * (1 - abs(d))
    x = np.stack((np.ones_like(d), abs(d), abs(a), abs(e), abs(d + e), d * a), -1)
    return np.concatenate((x, x * (2 * C - 1)[..., None]), -1)


def fit(d, a, C, target, weight):
    x = design(d, a, C).reshape(-1, 12)
    if (
        target.shape != (*d.shape, 2)
        or weight.shape != d.shape
        or (weight < 0).any()
        or not np.isfinite(target).all()
        or not abs(weight.sum() - 1) <= EPS
    ):
        raise ValueError("Invalid regression sample")
    wx = x.T * weight.ravel()
    gram = wx @ x + np.diag([0.0] + [0.01] * 11)
    rhs = wx @ target.reshape(-1, 2)
    beta = np.zeros((3, 12, 2))
    for i, cols in enumerate((np.arange(12), [0, 6], np.arange(6))):
        beta[i, cols] = np.linalg.solve(gram[np.ix_(cols, cols)], rhs[cols])
    return beta


def signals(data, hidden):
    labels, d = gain.relation(data)
    a = gain.wide.retrieve(
        hidden, data["order"], data["historyIndex"][:, 3], labels, np.zeros_like(d)
    )
    return d, a


def paths(route, state, confidence):
    if (
        route.shape != (128, 2)
        or state.shape != use.PATH
        or confidence.shape != use.PATH
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Invalid paths")
    slot = 2 * route[:, 0] + route[:, 1]
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced route")
    return state[..., slot], confidence[..., slot]


def examples(index, d, a, state, confidence, bank, prob):
    s, C = paths(index[:, :2], state, confidence)
    j = np.arange(128)
    votes = bank[:, [13, 45, 46]].transpose(0, 2, 1)[s, j]
    y = (votes[..., 1:] - votes[..., :1]) * (0.5 - index[:, 2, None])
    w = np.broadcast_to(prob[..., None] / 128, s.shape)
    return d[s, j], a[s, j], C, y, w


def training():
    estimate = io.load(cal.DEST, PINS[7159])["estimate"][1]
    mass = io.load(cal.file(7160, "score"), PINS[7160])["mass"][1]
    prob = probabilities(mass)
    panels = [[], []]
    for n, stop in ((7186, first), (7201, second)):
        src = stop.src.panel.src
        data = io.load(src.DEST, PINS[n])
        f = io.load(stop.src.DEST, PINS[n + 6])
        act = io.load(stop.DEST, PINS[n + 9])
        state = act["state"][..., 1, :]
        calls = act["calls"][..., 1, :]
        C = use.decide(f["q"], estimate, f["matches"], calls, state)["confidence"]
        for i, name in enumerate(src.MODELS):
            raw = io.load(src.file(n + 1 + i, name), PINS[n + 1 + i])
            d, a = signals(data, raw["hidden"])
            panels[i].append(
                examples(data["index"], d, a, state, C, f["bank"][i], prob)
            )
    for pair in panels:
        d, a, C, y, w = map(np.stack, zip(*pair, strict=True))
        yield d, a, C, y, w / 2


def metadata():
    return {
        "inputs": {str(n): PINS[n] for n in DEVELOPMENT},
        "modes": ["full", "confidence", "query"],
        "lambda": 0.01,
    }


if __name__ == "__main__":
    beta = np.stack([fit(*sample) for sample in training()])
    with WEIGHTS.open("x") as out:
        json.dump(dict(metadata(), beta=beta.tolist()), out, indent=2, allow_nan=False)
        out.write("\n")
