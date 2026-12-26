"""R6490. Learn within-ticket directions with controlled midpoint penalties."""

import numpy as np
import rtm_repair_contrastive_bound as b

p = b.p
io = b.io
PINS = b.PINS
DEST = b.file(6490, "fit")
WEIGHT = (0.0, 1.0, 10.0)


def pairs(a):
    ix = np.full((2, 48), -1)
    for j, (s, y) in enumerate(zip(a["train_index"], a["train_target"], strict=True)):
        if y not in (1, -1):
            raise ValueError("Bad direction")
        ix[int(y < 0), s] = j
    np.testing.assert_array_equal(np.sort(ix.ravel()), np.arange(96))
    q = a["train_pair"][ix]
    np.testing.assert_array_equal(q[0], q[1])
    return ix, q[0]


def solve(features, ix):
    # Hold out whole pairs when computing every centering constant.
    x = p.center(features, ix.ravel())
    center = x[ix].mean((0, 1))
    x = x - center
    a, r = x[ix]
    d = (a - r) / 2
    m = (a + r) / 2
    y = np.r_[np.ones(len(d)), np.zeros(len(m))]
    scores = []
    coeff = []
    for alpha in WEIGHT:
        design = np.concatenate([d, np.sqrt(alpha) * m])
        weights = design.T @ np.linalg.solve(
            design @ design.T + 0.5 * p.probe.RIDGE * np.eye(len(y)), y
        )
        scores.append(x @ weights)
        coeff.append(weights)
    return np.stack(scores), np.stack(coeff)


def parts(j, a):
    curr, dev, test = p.read(j, p.probe.MODELS[j])
    feat, _ = p.get_features(curr, dev, test, a)
    return [layer.mean(1) for layer in feat]


def report():
    a = io.load(p.data.DEST, PINS[6480])
    ix, _ = pairs(a)
    rows = []
    extra = {}
    for j, name in enumerate(p.probe.MODELS):
        scores, weights = solve(parts(j, a), ix)
        rows.append(scores[:, 96:])
        extra["coef_" + name] = weights
    return {
        "run": 6490,
        "registration": b.REG,
        "sources": [PINS[n] for n in (6429, 6430, 6463, 6464, 6480, 6481, 6482)],
        "weights": WEIGHT,
        "layout": "By model, midpoint penalty and 96 unpaired ticket queries then 24 ordinary controls. Evaluation is pointwise and does not retrieve an opposite instruction.",
    }, {"scores": np.stack(rows), "open": np.stack(rows) > 0, **extra}


if __name__ == "__main__":
    io.save(DEST, *report())
