"""R7075. Separate the physical answer write from the support score and its direct use."""

import numpy as np
import rtm_repair_axisprobe_data as src
import rtm_repair_iodelta_policy as prev
from rtm_repair_iodelta_policy import margin, vote

io, PINS = src.io, src.PINS
DEST = src.file(7075, "policy")
METHODS = (
    *prev.METHODS[:8],
    "answerWrite",
    "historyWrite",
    "directSlope",
    "agreementWrite",
    "agreementScore",
)
FLIPS = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not (length > 0).all():
        raise ValueError("Empty key")
    return x / length


def relation(parts):
    pair = unit(parts[:, :2].astype(float))
    return unit(pair[:, 1] - pair[:, 0])


def individual(raw, slots):
    key = relation(raw["historyParts"]).reshape(8, 2, 2, 2, -1)
    first, second = key[slots[:, 0], slots[:, 1]].transpose(1, 0, 2, 3)
    z = relation(raw["parts"])[:, None]
    diff = (first - second) / 2
    den = (diff**2).sum(-1)
    if (den <= 1e-24).any():
        raise ValueError("Indistinguishable individual keys")
    score = ((z - (first + second) / 2) * diff).sum(-1) / den
    return np.clip(score, -1, 1)


def agreement(singles, pooled):
    if pooled.shape != (4, 64) or singles.shape != (64, 2):
        raise ValueError("Missing individual votes")
    opinions = vote(singles[None] * FLIPS[:, None, :])
    full = vote(pooled)
    return (full != 0) & (opinions == full[..., None]).all(-1)


def slopes(raw, idx):
    a, y = margin(raw["calibrationLogits"])
    s = raw["calibrationScore"][1, :, 0]
    mask = idx[None, :, 0] != np.arange(8)[:, None]
    denom = mask @ (s * s)
    if (denom <= 0).any() or (mask.sum(-1) != 56).any():
        raise ValueError("Cannot estimate write response")
    return (mask @ (s * (y - a))) / denom


def decisions(raw, route, h, beta, b):
    if route.shape != (64, 2):
        raise ValueError("Only group and language used for lookup")
    groups = route[:, 0]
    scores = raw["score"]
    single = individual(raw, route)
    gate = agreement(single, scores[[1, 2, 8, 9], :, 0])
    log = raw["logits"]
    m = margin(log)
    a = m[0]
    values = []
    for j, k in enumerate((1, 2, 8, 9)):
        s = scores[k, :, 0]
        y = m[k]
        features = prev.design(a, y, scores[k], h[j])
        fit = [
            (x * beta[groups, n, : x.shape[1]]).sum(-1) for n, x in enumerate(features)
        ]
        legacy = m[(6, 7, 11, 12)[j]]
        values.append(
            np.stack(
                [
                    *fit,
                    a,
                    *scores[k].T,
                    h[j],
                    y,
                    legacy,
                    a + b[groups] * s,
                    np.where(gate[j], y, a),
                    np.where(gate[j], s, a),
                ]
            )
        )
    values = np.stack(values)
    choices = vote(values)
    top = vote(m)
    expected = np.where(groups == 4, 2, 1)
    t = np.arange(64)
    restores = [3, 5, 10]
    checks = np.array(
        [
            abs(log[restores] - log[1]).max(),
            abs(log[4] - log[expected, t]).max(),
            abs(raw["ordinaryError"]).max(),
            (top[restores] != top[1]).sum(),
            (top[4] != top[expected, t]).sum(),
            (raw["ordinaryFirst"] != raw["ordinaryLast"]).sum(),
            (top[4] != top[1]).sum(),
            (top[1] != top[2]).sum(),
            (top[1] != top[0]).sum(),
            (top[1] != top[6]).sum(),
            (top[1] != choices[0, 4]).sum(),
            (top[1] != choices[0, 10]).sum(),
        ]
    )
    return choices, values, gate, single, checks


def report():
    data = io.load(src.DEST, PINS[7072])
    route = data["index"][:, :2]
    train = data["calibrationIndex"]
    old_h = prev.visible(data, data["calibration"], train[:, :2])
    h = np.stack(
        [
            prev.visible(
                dict(data, receipt=data["receipt"] * signs[data["historyIndex"][:, 3]]),
                data["prompt"],
                route,
            )
            for signs in FLIPS
        ]
    )
    layers = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7073 + j, name), PINS[7073 + j])
        coeff = prev.train(raw, train, old_h)
        b = slopes(raw, train)
        layers.append((*decisions(raw, route, h, coeff, b), coeff, b))
    choice, values, gate, singles, checks, beta, slope = (
        np.stack(x) for x in zip(*layers, strict=True)
    )
    passed = (checks[:, :3] <= 0.002).all(1) & (checks[:, 3:6] == 0).all(1)
    return {
        "run": 7075,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7072, 7073, 7074)],
        "methods": METHODS,
        "layout": "Model, label state (intact, full, variant 0, variant 1 inverted), reader, ticket. The gate uses nonzero agreement between both individual votes and the pooled score. Check columns are restoration/local/ordinary errors and mismatches, local and total changes, differences from disabled, legacy, score and slope.",
    }, {
        "choice": choice,
        "values": values,
        "gate": gate,
        "individual": singles,
        "checks": checks,
        "beta": beta,
        "slope": slope,
        "passed": passed,
        "character": h,
        "calibrationCharacter": old_h,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
