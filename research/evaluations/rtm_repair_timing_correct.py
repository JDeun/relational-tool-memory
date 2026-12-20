"""R6245. Keep an unspent inspection when skipping an earlier opportunity."""

import numpy as np
import rtm_repair_timing_bellman as independent
import rtm_repair_timing_plan as plan

train = plan.train
io = train.io
PINS = train.PINS
REG = "7482b4c527e9d4c2d9eb38861771788fb06f8d04"
DEST = train.data.file(6245, "timing-correct")


def estimates(features, previous, last):
    chance, loss, lo, frac = features
    spent = previous[int(last)]
    keep = previous[1]
    future = spent[lo] * (1 - frac) + spent[lo + 1] * frac
    no_ticket = loss + future[0]
    delay = loss + keep[lo[0]] * (1 - frac[0]) + keep[lo[0] + 1] * frac[0]
    inspect = 0.14 + chance * future[2] + (1 - chance) * future[1]
    return no_ticket, delay, inspect


def solve(p, weight):
    features = train.inputs(p)
    values = np.zeros((13, 2, 129))
    savings = []
    for n in range(1, 13):
        last = n % 4 == 1
        spent, delay, buy = estimates(features, values[n - 1], last)
        values[n, 0] = weight @ spent
        values[n, 1] = weight @ (buy if last else np.minimum(delay, buy))
        savings.append(delay - buy)
    return values, np.stack(savings)


def policies(p, values):
    features = train.inputs(p)
    choice = []
    for horizon in (12, 4):
        row = []
        for j in range(4):
            _, delay, buy = estimates(features, values[horizon - j - 1], j == 3)
            row.append((j == 3) | (delay - buy > 1e-12))
        choice.append(row)
    ambiguous = (p >= 0.25) & (p <= 0.75)
    other = np.broadcast_to(ambiguous[:, None], features[0].shape)
    choice.append([other, other, other, np.ones_like(other)])
    return np.array(choice)


def report():
    x = io.load(train.DEST, PINS[6240])
    a = io.load(plan.fresh.policy.DEST, PINS[6226])
    p, w = x["p"], x["weight"]
    v, s = solve(p, w)
    for h in (4, 12):
        vref, sref = independent.solve(p, w, h)
        np.testing.assert_allclose(v[: h + 1], vref, rtol=0, atol=2e-12)
        np.testing.assert_allclose(s[:h], sref, rtol=0, atol=2e-12)
    out = {"values": v, "savings": s}
    for pre in train.data.COHORTS:
        out[pre + "_buy"] = policies(a[pre + "_p"], v)
    return {
        "run": 6245,
        "registration": REG,
        "sources": [PINS[6240], PINS[6226]],
        "methods": plan.METHODS[:3],
        "layout": "Reuse only p and training weights from R6240. Correct values and savings as in R6240, decisions as in R6241. Both horizons checked against an independent recursion before scoring.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
