"""R6377. Integer probability masses for a known conjunction and one observation."""

from fractions import Fraction
from math import comb

import numpy as np
import rtm_repair_cause_support as support

io = support.io
PINS = support.PINS
DEST = support.file(6377, "limit")
ACTION = (np.array([0]), np.arange(1, 5), np.arange(5, 9), np.arange(1, 9))


def evidence(u, mixed):
    bits = support.PAIR
    kind, mask, rev = (u[k] for k in ("kind", "mask", "reverse"))
    context = np.array(
        [
            (i, j, x, e, c)
            for i, j in np.argwhere((bits @ bits.T) == 1)
            for x, e, c in np.ndindex(16, 2, 5)
        ]
    )
    i, j, x, e, c = context.T
    history = np.stack(
        [np.zeros_like(bits[i]), np.ones_like(bits[i]), bits[i], 1 - bits[i]], axis=1
    )
    prediction = support.rule(history, kind, mask, rev)
    target = support.rule(bits[j], kind, mask, rev)
    matches = (prediction == ((x[:, None] >> np.arange(4)) % 2)[..., None]).sum(1)
    audit = np.array([comb(4, int(k)) for k in c])
    source = np.where(
        target == e[:, None],
        4 ** (c[:, None] + 1) + 4 ** (4 - c[:, None]),
        4 ** c[:, None] + 4 ** (5 - c[:, None]),
    )
    prior = np.where(kind == 0, 3, 2) if mixed else (kind == 2).astype(int)
    weights = 9**matches * prior * audit[:, None] * source
    total = 24 * 10**4 * 2 * 5**5 * prior.sum()
    if weights.dtype.kind not in "iu" or weights.sum() != total:
        raise ValueError("Likelihood normalization")
    return context, weights, target


def outcomes(weights, target, receipt):
    # For each feasible receipt return optimal mass, tie count and the
    # compatible rules that would receive credit under uniform tie breaking.
    w = weights * receipt
    hit = (w * target).sum(-1)
    miss = w.sum(-1) - hit
    maximum = w.max(-1)
    chosen = np.where(target == 1, (hit >= miss)[:, None], (miss >= hit)[:, None])
    return (
        np.stack([np.maximum(hit, miss), maximum]),
        np.stack([1 + (hit == miss).astype(int), (w == maximum[:, None]).sum(-1)]),
        np.stack([w * chosen, w * (w == maximum[:, None])]),
    )


def summarize(weights, target, answers, kind):
    rows = len(weights)
    actions = np.concatenate([np.zeros((1, weights.shape[-1]), int), answers])
    optimum = np.zeros((2, rows, len(actions)), np.int64)
    groups = []
    for i, a in enumerate(actions):
        for bit in (0, 1):
            value, divisor, winner = outcomes(weights, target, a == bit)
            optimum[:, :, i] += value
            per = np.stack([winner[..., kind == k].sum(-1) for k in range(3)], -1)
            groups.append((i, divisor, per))
    support_mass = np.array([weights[:, kind == k].sum() for k in range(3)])
    fractions = []
    choices = []
    for allowed in ACTION:
        maximum = optimum[:, :, allowed].max(-1)
        best = (optimum == maximum[..., None]) & np.isin(np.arange(9), allowed)
        choices.append(best)
        tie = best.sum(-1)
        maxdiv = 32 * 8
        cells = np.zeros((2, maxdiv + 1, 3), np.int64)
        for index, denominator, per in groups:
            if index not in allowed:
                continue
            for objective in (0, 1):
                use = best[objective, :, index]
                np.add.at(
                    cells[objective],
                    (denominator * tie)[objective, use],
                    per[objective, use],
                )
        for objective in (0, 1):
            num = [
                sum(
                    Fraction(int(count), i)
                    for i, count in enumerate(cells[objective, :, k])
                    if count
                )
                for k in range(3)
            ]
            assert sum(num) == int(maximum[objective].sum())
            prob = [sum(num) / int(weights.sum())] + [
                x / int(d) if d else Fraction(-1)
                for x, d in zip(num, support_mass, strict=True)
            ]
            fractions.append([str(q) for q in prob])
    exact = np.array(fractions).reshape(4, 2, 4)
    rate = np.vectorize(lambda x: float(Fraction(x)), otypes=[float])(exact)
    return {
        "utility": optimum,
        "choices": np.stack(choices),
        "fraction": exact,
        "rate": rate,
    }


def calculate(n, mixed):
    u = io.load(support.DEST, PINS[6376])
    context, w, y = evidence(u, mixed)
    result = summarize(w, y, u["answers"], u["kind"])
    return {
        "run": n,
        "registration": support.REG,
        "source": PINS[6376],
        "methods": support.METHODS,
        "layout": "Exact rates by allowed actions, optimized direction or rule with polarity, aggregate then single, XOR, AND (-1 absent). Uniform among tied experiments and predictions. Context columns are historical split, unseen target, recorded bits, episode and count.",
    }, {"context": context, "weight": w, "target": y, **result}


if __name__ == "__main__":
    io.save(DEST, *calculate(6377, False))
