"""Contract the next orientation moments without expanding the hidden chain again."""

import json

import numpy as np
import rtm_repair_memodaydory_marshopaljay as c
from rtm_repair_memodaydory_marshopaljay import a, b, f, g, h, u, utility

SEEDS = range(258901001, 258901005)
ARMS = (*h.ARMS, "short", "projected")
S = np.array([[1.0], [-1.0]])
O = S.ravel()


def moments(n):
    r = u.hazard(n + 2)
    h3 = u.hazard(n + 3)
    keep = (1 - r) * (1 - 2 * h3)
    return np.array(
        [[1 - 2 * r, 1, 0.2], [keep - 0.6 * r, 1, 0.04], [keep + 0.6 * r, 1, 0.2]]
    )


def future(z, diff, signs, limit):
    # z after transition one, axes = response, phase, lag, orientation.
    a0, b0 = 0.16, 0.76
    g2, g3, g23 = moments(len(signs))
    prev = 1 - 2 * signs[-1] if signs else 0
    center = z.sum((1, 2, 3))
    values = [center + S * diff]
    if limit >= 2:
        r1 = z[:, :, 1] @ O
        r2 = z[:, :, 2] @ O
        second = a0 * values[0] + b0 * (S * (r1 @ g2) + prev * (r2 @ g2))
        values.append(second)
        if limit >= 3:
            tail = a0 * (r2 @ g3) + b0 * prev * (z[:, :, 2].sum(2) @ g23)
            values.append(a0 * second + b0 * S * tail)
    return np.stack(values)


def reduce(state, signs, channel, limit, projected=False):
    mass = channel @ u.mode(state)
    if projected:
        post = (
            state[None]
            * channel[:, None, None, None, :]
            / mass[:, None, None, None, None]
        )
        joint = b.advance(post.sum(-1), len(signs) + 1)
        first, _, _ = next(c.rollout(state, signs, channel, 1))
        series = future(joint, 0.0, signs, limit) * (2 * first - 1)
    else:
        _, z, diff = next(c.rollout(state, signs, channel, 1))
        series = future(z, diff, signs, limit)
    return (1 + series) * 0.5


def value(forecast, mass, curve):
    return (np.interp(forecast, utility.GRID, curve) @ mass).sum(0)


def select(state, signs, curve, tabs, bits, pool, arm):
    limit = min(3, 23 - len(signs))
    metrics = {"eligible": 0, "retained": 0, "crossing": 0, "lost": 0, "horizon": 0}
    if limit == 0:
        return 0, metrics
    channel = tabs[0].sum(2)
    mass = channel @ u.mode(state)
    ix = list(bits[:2])

    def pick(p):
        vals = value(p, mass, curve)
        return f.rank(vals[ix]), vals

    if arm == 1:
        return pick(reduce(state, signs, channel, limit, True))[0], {}
    if arm == 2:
        return pick(np.stack(list(b.forecast(state, signs, channel, limit))))[0], {}
    p = reduce(state, signs, channel, limit)
    idx, scores = pick(p)
    # Independent evaluation of the same frozen choice, never fed back into selection.
    ref = np.stack(list(b.forecast(state, signs, channel, limit)))
    assert np.max(np.abs(ref - p)) < 1e-12 and pick(ref)[0] == idx
    approx = reduce(state, signs, channel, limit, True)
    assert np.max(np.abs(approx[0] - p[0])) < 1e-12
    projected = pick(approx)[0]
    metrics.update(
        eligible=int(limit > 1),
        retained=int(np.max(np.abs(approx - p)) > 1e-12),
        crossing=int(idx != projected),
        lost=round(1e9 * (scores.max() - scores[bits[projected]])),
        horizon=limit,
    )
    return idx, metrics


def validate(seed, k, counts, curves, widths):
    selectors = [
        lambda *args: select(*args, 0),
        lambda *args: select(*args, 2),
        lambda s, l, c, t, b, p: (b[:2].index(0), {}),
        lambda s, l, c, t, b, p: (b[:2].index(1), {}),
        b.myopic,
        lambda *args: select(*args, 1),
    ]
    traces = [h.collect(seed, 4, k, counts, curves, sel) for sel in selectors]
    for r, s in zip(traces[0][0], traces[1][0], strict=True):
        assert r[2] == s[2] and np.array_equal(r[7], s[7])
    logs = h.sessions(traces, widths, ARMS[len(h.BASE) :])
    for x, y in zip(logs[0], logs[1], strict=True):
        assert x[1]["same"] == y[1]["analytic"]
        assert x[1]["memory"] == y[1]["cross"]
    return g.compare(logs, ARMS, "analytic", seed, k)


def batch(seed):
    params = h.d.fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
