"""Propagate the common and directional components until the last affected delay."""

import json

import numpy as np
import rtm_repair_memodaydory_ambercliffrobin as h
from rtm_repair_memodaydory_ambercliffrobin import a, d, f, g, u, utility

SEEDS = range(258301001, 258301005)
ARMS = h.ARMS


def advance(z, t):
    early, once, repeat = z.transpose(1, 0, 2, 3)
    move = u.hazard(t) * early
    arrival = move[:, :, ::-1] / 2
    return np.stack(
        (
            early - move,
            once + arrival,
            0.6 * repeat + 0.4 * repeat[:, :, ::-1] + arrival,
        ),
        axis=1,
    )


def forecast(state, signs, channel, limit):
    # p(M=1)-p(M=0) after each of the two possible current replies.
    mass = channel @ u.mode(state)
    z = (
        channel[:, 1, None, None, None] * state[..., 1]
        - channel[:, 0, None, None, None] * state[..., 0]
    ) / mass[:, None, None, None]
    orientation = np.array([1.0, -1.0])
    diff = np.zeros(2)
    n = len(signs)
    for j in range(1, limit + 1):
        z = advance(z, n + j)
        diff = 0.16 * diff + 0.76 * (z[:, :, j - 1] @ orientation).sum(1)
        factor = np.full((3, 2), 0.16)
        for lag in range(j, 3):
            i = n + j - 1 - lag
            if i >= 0:
                factor[lag] += 0.76 * orientation * (1 - 2 * signs[i])
        z *= factor
        center = z.sum((1, 2, 3))
        yield (1 + center + np.array([[1], [-1]]) * diff) * 0.5


def bounds(state, curve, limit):
    # Lag ell first uses the current action at ell+1, then future signs are uniform.
    weights = state.sum((0, 2, 3))
    lip = np.max(np.abs(np.diff(curve))) * 64
    return [
        lip * 0.76 * sum(weights[l] * 0.92**l * 0.16 ** (j - 1 - l) for l in range(j))
        for j in range(1, limit + 1)
    ]


def predict(state, signs, curve, channel, limit, prune):
    mass = channel @ u.mode(state)
    cap = bounds(state, curve, limit)
    total = np.zeros(2)
    values = []
    for j, p in enumerate(forecast(state, signs, channel, limit)):
        step = np.interp(p, utility.GRID, curve) @ mass
        delta = step[0] - step[1]
        assert abs(delta) <= cap[j] + 2e-12
        values.append(delta)
        total += step
        if prune and abs(total[0] - total[1]) > sum(cap[j + 1 :]) + f.EPS + 1e-11:
            break
    return total, values


def pick(state, signs, curve, tabs, bits, pool):
    limit = min(3, 23 - len(signs))
    channel = tabs[0].sum(2)
    short, path = predict(state, signs, curve, channel, limit, True)
    full, reference = predict(state, signs, curve, channel, limit, False)
    idx = f.rank(short[list(bits[:2])])
    assert idx == f.rank(full[list(bits[:2])])
    one = f.rank(d.expected(state, False, signs, curve, tabs, bits, pool)[:2])
    if limit:
        assert (
            abs(
                (1 - 2 * bits[0]) * reference[0]
                - (
                    d.expected(state, False, signs, curve, tabs, bits, pool)[0]
                    - d.expected(state, False, signs, curve, tabs, bits, pool)[1]
                )
            )
            < 2e-12
        )
    return idx, {
        "available": limit,
        "used": len(path),
        "stopped": int(len(path) < limit),
        "disagree": int(one != idx),
        "margin": round(1e9 * abs(full[0] - full[1])),
        "delaygain": round(1e9 * (full.max() - full[bits[one]])),
    }


def myopic(s, l, c, t, b, p):
    return f.rank(d.expected(s, False, l, c, t, b, p)[:2]), {}


def validate(seed, k, counts, curves, widths):
    selectors = [pick, myopic] + [
        lambda s, l, c, t, b, p, bit=bit: (b[:2].index(bit), {}) for bit in (0, 1)
    ]
    traces = [h.collect(seed, 4, k, counts, curves, choose) for choose in selectors]
    return g.compare(
        h.sessions(traces, widths, ARMS[len(h.BASE) :]), ARMS, "analytic", seed, k
    )


def batch(seed):
    params = d.fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
