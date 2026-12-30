"""Adapt a fixed number of eight-event requests to current destination risks."""

import json
from math import comb

import numpy as np
import rtm_repair_memodaydory_teagrovelark as routing

SEEDS = range(208701001, 208701005)
N, H = np.array([(n, h) for n in range(9) for h in range(n + 1)]).T
C = np.array([comb(8, n) * comb(n, h) for n, h in zip(N, H, strict=True)])


def outcomes(a, b, strength):
    mass = np.minimum(1.0, a + b)
    mean = np.divide(a, a + b, out=np.full(len(a), 0.5), where=a + b > 0)

    def rising(v):
        return np.column_stack(
            [np.ones(len(v)), np.cumprod(v[:, None] + np.arange(8), axis=1)]
        )

    left = rising(strength * mean)
    right = rising(strength * (1.0 - mean))
    total = rising(strength)
    prob = C * mass[:, None] ** N * (1.0 - mass[:, None]) ** (8 - N)
    prob *= left[:, H] * right[:, N - H] / total[:, N]
    shift = mass[:, None] * (H - N * mean[:, None]) / (strength[:, None] + N)
    return prob, shift


def gain(P, w, live, pub, ab, S, counts):
    rows = S.reshape(-1, S.shape[-1])
    left, right = ab
    i = np.arange(len(left))
    pmf, step = outcomes(rows[i, left], rows[i, right], 4.0 + counts)
    row, col = np.nonzero(live[:, None] & (w > 0.0))
    if len(row) == 0:
        return np.zeros(len(i))
    first, second = left[col], right[col]
    base = P[row]
    m = np.arange(len(row))
    x = base[m, first]
    y = base[m, second]
    peak = base.max(1)
    base[m, first] = base[m, second] = -np.inf
    third = base.max(1)
    move = step[col] * w[row, col, None]
    best = np.maximum(third[:, None], np.maximum(x[:, None] + move, y[:, None] - move))
    value = ((best - peak[:, None]) * pmf[col]).sum(1)
    mate = row ^ 1
    scale = np.where(live[mate], P[mate].max(1), P[mate, pub[mate]])
    return np.bincount(col, weights=np.maximum(value, 0.0) * scale, minlength=len(i))


def sequence(seed, ask, F, T, ab, P, weight, allowed, pub):
    current = T
    scores = P.copy()
    pos = np.zeros(len(ab[0]), int)
    neg = np.zeros_like(pos)
    ids = []
    events = []
    first = None
    for _ in range(12):
        utility = gain(scores, weight, allowed, pub, ab, current, pos + neg)
        if first is None:
            first = int((utility > 1.0e-12).sum())
        if utility.max() <= 1.0e-12:
            utility = routing.priorities(scores, weight, allowed, pub, ab, current) / (
                1.0 + pos + neg
            )
        chosen = int(utility.argmax())
        reply = routing.ask_block(ask, F, np.array([chosen]))[0]
        ids.append(chosen)
        events.append(reply)
        pos[chosen] += int((reply == 1).sum())
        neg[chosen] += int((reply == -1).sum())
        current, delta = routing.transfer(T, ab, pos, neg)
        scores = P.copy()
        for row in np.flatnonzero(delta):
            change = weight[:, row] * delta[row]
            scores[:, ab[0, row]] += change
            scores[:, ab[1, row]] -= change
    return np.array(ids), np.asarray(events), first


def trial(seed, k, trained, r, n=256):
    return routing.trial(seed, k, trained, r, n, sequence, routing.static)


def batch(seed):
    trained = routing.a.c.fit(seed + 50)
    rate = routing.fast.sensor.learn(seed)
    return [
        list(routing.fast.gate.d.WIDTH),
        [trial(seed + 100 * k, k, trained, rate) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
