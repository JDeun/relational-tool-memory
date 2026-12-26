"""R6240. Learn a shared inspection policy from training-only forecast frequencies."""

import numpy as np
import rtm_repair_fresh_kernel as fresh

REG = "51636058adc2754dc40d91063b64722ba04e7502"
data = fresh.data
io = data.io
PINS = data.PINS
DEST = data.file(6240, "timing-train")
G = fresh.GRID


def inputs(p):
    q = G * p[:, None] + (1 - G) * (1 - p[:, None])
    chance = 0.1 + 0.8 * q
    loss = np.minimum(q, 1 - q)
    lo, frac = fresh.process.transfers(G, p, 0.02)
    return chance, loss, lo, frac


def estimates(features, previous, last):
    chance, loss, lo, frac = features
    values = previous[int(last)]
    future = values[lo] * (1 - frac) + values[lo + 1] * frac
    skip = loss + future[0]
    buy = 0.14 + chance * future[2] + (1 - chance) * future[1]
    return skip, buy


def solve(p, weight):
    features = inputs(p)
    values = np.zeros((13, 2, len(G)))
    savings = []
    for n in range(1, 13):
        last = n % 4 == 1
        skip, buy = estimates(features, values[n - 1], last)
        values[n, 0] = weight @ skip
        values[n, 1] = weight @ (buy if last else np.minimum(skip, buy))
        savings.append(skip - buy)
    return values, np.stack(savings)


def report():
    old = fresh.policy.old
    a = io.load(old.data.DEST, PINS[6170])
    fit = io.load(old.DEST, PINS[6173])
    raw = old.counts.predict(*old.encode(a, "train"), fit)
    p, counts = np.unique(raw**2 / (raw**2 + (1 - raw) ** 2), return_counts=True)
    if counts.sum() != 8192:
        raise ValueError("Training population")
    weight = counts / len(raw)
    values, savings = solve(p, weight)
    return {
        "run": 6240,
        "registration": REG,
        "sources": [PINS[6170], PINS[6173]],
        "layout": "Training-only forecast distribution. Value by remaining request count, ticket (0 spent, 1 available) and belief. Savings by remaining minus one, forecast and belief. Last unused ticket forced.",
    }, {"p": p, "weight": weight, "values": values, "savings": savings}


if __name__ == "__main__":
    io.save(DEST, *report())
