"""R7291. Learn whether a case direction is useful before choosing a middle write."""

import numpy as np
import rtm_repair_latepair_data as a
import rtm_repair_queryfit_policy as prior
import rtm_repair_repeatlate_data as b
import rtm_repair_reweigh_data as d
import rtm_repair_valuelate_data as c
from rtm_repair_reliant_audit import _vote
from rtm_repair_reweigh_check import _coordinates

io, PINS = prior.io, prior.PINS
REG = "c00d3e11417c5b8a73aecef4357d6e975f2cf0b5"
PANELS = ((7186, a), (7201, b), (7225, c), (7270, d))
SOURCES = tuple(n + k for n, _ in PANELS for k in range(3)) + (7285, 7286, 7287, 7288)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-fitcase-{label}.json"


DEST = file(7291, "policy")


def design(hidden, order, slot, gram, cross):
    # No receipt or held-out answer needed. Swapping either historical output
    # changes the signs of both its coordinate and its channel contrasts.
    if (
        slot.shape != (128,)
        or not np.isin(slot, range(16)).all()
        or not np.array_equal(np.sort(order, axis=1), 4 * slot[:, None] + np.arange(4))
    ):
        raise ValueError("History and query routes disagree")
    x = _coordinates(hidden, order)
    i = np.arange(2)
    length = 1 - gram[slot][:, :, i, 2 + i]
    diff = cross[:, :, :2] - cross[:, :, 2:]
    z = np.divide(diff, length, out=np.zeros_like(diff), where=length > 1e-12).clip(
        -1, 1
    )
    support = _vote(x)[..., None] * z.transpose(0, 2, 1)[:, None]
    features = np.concatenate(
        [np.stack([np.ones_like(x), abs(x), x * x], -1), support], -1
    )
    if features.shape != (128, 2, 2, 7) or not np.isfinite(features).all():
        raise ValueError("Invalid directional features")
    return features, x


def inputs(data, hidden):
    slot = data["index"][:, :2] @ [2, 1]
    x, coord = design(hidden, data["order"], slot, data["gram"], data["cross"])
    clean = (
        coord
        * data["receipt"].reshape(16, 4)[slot, None, :2]
        * np.array([1, -1])[:, None]
    )
    return x, clean


def training(model):
    for n, src in PANELS:
        data = io.load(src.DEST, PINS[n])
        hidden = io.load(
            src.file(n + 1 + model, src.MODELS[model]), PINS[n + 1 + model]
        )["hidden"]
        yield data, hidden


def train(panels):
    features = []
    response = []
    for data, hidden in panels:
        x, clean = inputs(data, hidden)
        gold = (0.5 - data["index"][:, 2])[:, None, None] * np.array([1, -1])[:, None]
        features.append(x.reshape(-1, 7))
        response.append((0.5 + gold * _vote(clean)).ravel())
    x = np.vstack(features)
    y = np.concatenate(response)
    beta = np.zeros((2, 7))
    for k, width in enumerate((3, 7)):
        t = x[:, :width]
        beta[k, :width] = np.linalg.solve(
            t.T @ t + np.diag([0] + [8] * (width - 1)), t.T @ y
        )
    return beta


def route(u, magnitude, confidence, slot):
    if (
        u.shape != (128, 2, 2)
        or magnitude.shape != u.shape
        or confidence.shape != (*prior.prev.PATH, 2)
        or not np.isin(slot, np.arange(16)).all()
        or any(
            not ((a >= -1e-12) & (a <= 1 + 1e-12)).all()
            for a in (u, magnitude, confidence)
        )
    ):
        raise ValueError("Invalid probability or coordinate")
    c = confidence.reshape(-1, 16, 2)[:, slot, None]
    rank = (2 * c - 1) * (2 * u - 1)
    eligible = (c.min(-1) >= 0.75 - 1e-12) & (rank.max(-1) > 1e-12)

    def diff(a):
        return _vote(a[..., 0] - a[..., 1])

    agreement = diff(rank) * diff(magnitude)
    return np.where(
        eligible, np.where(agreement == 0, 3, np.where(agreement > 0, 1, 2)), 0
    ).astype(np.int8)


def predict(raw, trace, actions, fixed):
    # Each display can choose independently before the following frozen layers.
    row = np.arange(128)[:, None]
    view = np.arange(2)

    def lookup(x, k):
        return x[5 + fixed[..., None] + 4 * actions[k], row, view]

    margin = raw["logits"].astype(float) @ np.array([1, -1])

    def ballot(k):
        return _vote(lookup(margin, k) @ np.array([1, -1]))

    small = ballot(0)
    votes = np.empty((*small.shape, 245), np.int8)
    votes[..., 0] = ballot(1)
    off = margin[0] @ np.array([1, -1])
    d = trace["drop"][5 + fixed, np.arange(128)]

    def pair(name):
        x = lookup(trace[name][..., 0], 1)
        return (x[..., 0] - x[..., 1]) / 2

    e = (1 - abs(d)) * pair("case")
    k = 1
    for lhs, rhs in ((d, e), (d + e, pair("evidence")), (d + e, pair("midDot") / 0.08)):
        for g, h in prior.prev.gain.PAIRS:
            votes[..., k] = _vote(off + g * lhs + h * rhs)
            k += 1
    votes[..., 244] = _vote(d + e)
    return small, votes


def evaluate(data, raw, f, beta):
    slot = data["index"][:, :2] @ [2, 1]
    x, part = inputs(data, raw["hidden"])
    u = np.einsum("...j,kj->k...", x, beta).clip(0, 1)
    acts = np.stack([route(value, abs(part), f["confidence"], slot) for value in u])
    trace = prior.read(data, raw["hidden"], raw["bank"], raw["axis"])
    fixed = f["state"].reshape(-1, 16)[:, slot]
    small, votes = predict(raw, trace, acts, fixed)
    return {
        "u": u,
        "part": part,
        "actions": acts,
        "small": small,
        "votes": votes,
        "beta": beta,
    }


def report():
    data, _, _, raws = prior.inputs()
    f = io.load(prior.DEST, PINS[7288])
    results = [evaluate(data, raw, f, train(training(j))) for j, raw in enumerate(raws)]
    return {
        "run": 7291,
        "registration": REG,
        "sources": [PINS[i] for i in SOURCES],
        "layout": "Model, then small/full for coefficients, utility and actions. Actions 0 late only, 1 weighted, 2 swapped, 3 equal. Votes use the R7288 direct columns following per-display actions. Earlier four panels alone supply training labels.",
    }, {
        **{k: np.stack([x[k] for x in results]) for k in results[0]},
        "calls": f["calls"],
        "use": f["use"],
        "stages": f["stages"],
        "old": f["raw"],
        "passed": f["passed"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
