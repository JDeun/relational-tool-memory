"""R7084. Compare two internal writes against frozen external controls."""

import numpy as np
import rtm_repair_iodelta_policy as prev
import rtm_repair_unique_data as src
from rtm_repair_axisprobe_policy import FLIPS, individual
from rtm_repair_iodelta_policy import margin, vote

io, PINS = src.io, src.PINS
DEST = src.file(7084, "policy")
METHODS = (
    *prev.METHODS[:8],
    "answerWrite",
    "combinedWrite",
    "directSlope",
    "agreementWrite",
    "agreementScore",
    "combinedScore",
    "combinedSlope",
)


def agreement(singles, pooled):
    if pooled.shape != (4, 256) or singles.shape != (256, 2):
        raise ValueError("Missing individual votes")
    opinions = vote(singles[None] * FLIPS[:, None, :])
    full = vote(pooled)
    return (full != 0) & (opinions == full[..., None]).all(-1)


def decisions(raw, route, h, beta, b):
    if route.shape != (256, 2):
        raise ValueError("Only group and language used for lookup")
    groups = route[:, 0]
    scores = raw["score"]
    single = individual(raw, route)
    gate = agreement(single, scores[1:5, :, 0])
    log = raw["logits"]
    m = margin(log)
    a = m[0]
    values = []
    for j, k in enumerate(range(1, 5)):
        s = scores[k, :, 0]
        y = m[k]
        features = prev.design(a, y, scores[k], h[j])
        fit = [
            (x * beta[groups, n, : x.shape[1]]).sum(-1) for n, x in enumerate(features)
        ]
        combined = m[k + 4]
        z = (features[1][:, 1:5] * beta[groups, 1, 1:5]).sum(-1)
        values.append(
            np.stack(
                [
                    *fit,
                    a,
                    *scores[k].T,
                    h[j],
                    y,
                    combined,
                    a + b[groups] * s,
                    np.where(gate[j], y, a),
                    np.where(gate[j], s, a),
                    z,
                    a + b[groups] * np.tanh(z / 2),
                ]
            )
        )
    values = np.stack(values)
    choices = vote(values)
    top = vote(m)
    expected = np.where(groups == 2, 6, 5)
    t = np.arange(256)
    checks = np.array(
        [
            abs(log[10] - log[5]).max(),
            abs(log[9] - log[expected, t]).max(),
            abs(raw["ordinaryError"]).max(),
            (top[10] != top[5]).sum(),
            (top[9] != top[expected, t]).sum(),
            (raw["ordinaryFirst"] != raw["ordinaryLast"]).sum(),
            (top[9] != top[5]).sum(),
            (top[5] != top[6]).sum(),
            (top[5] != top[0]).sum(),
            (top[5] != top[1]).sum(),
            (top[5] != choices[0, 13]).sum(),
            (top[5] != choices[0, 14]).sum(),
        ]
    )
    return choices, values, gate, single, checks


def report():
    data = io.load(src.DEST, PINS[7081])
    route = data["index"][:, :2]
    h = data["character"]
    layers = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7082 + j, name), PINS[7082 + j])
        coeff = data["beta"][j]
        b = data["slope"][j]
        layers.append((*decisions(raw, route, h, coeff, b), coeff, b))
    choice, values, gate, singles, checks, beta, slope = (
        np.stack(x) for x in zip(*layers, strict=True)
    )
    passed = (checks[:, :3] <= 0.002).all(1) & (checks[:, 3:6] == 0).all(1)
    return {
        "run": 7084,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7081, 7082, 7083)],
        "methods": METHODS,
        "layout": "Model, label state (intact, full, variant 0, variant 1 inverted), reader, ticket. The gate uses nonzero agreement between both individual votes and the pooled score. Check columns are restoration/local/ordinary errors and mismatches, local and total changes, differences from disabled, original write, combined score and combined slope.",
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
    }


if __name__ == "__main__":
    io.save(DEST, *report())
