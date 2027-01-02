"""Evaluate a depth-three policy without acting on an unobserved response."""

import json

import numpy as np
import rtm_repair_memodaydory_birchlakegull as y
from rtm_repair_memodaydory_birchlakegull import GRID, a, b, f, h, u, x

SEEDS = range(260501001, 260501005)
ARMS = (*h.BASE, "full", "lag", "short", "three", "two")


def group(channels, k=4):
    assert np.max(np.abs(channels[:, 0, 0] - channels[:, 1, 1])) < 1e-12
    error = (
        np.sort(np.minimum(channels[:, 0, 0], channels[:, 1, 0])).reshape(k, -1).mean(1)
    )
    return np.eye(2)[None] * (1 - 2 * error[:, None, None]) + error[:, None, None]


def triple(states, signs):
    # i=2*s+y, t and v are the next two chosen bits.
    moved = np.stack([b.advance(states[..., m], len(signs) + 2) for m in range(2)], -1)
    rate = np.array(
        [[u.rates([*signs, i // 2, t])[:, :, 0] for t in (0, 1)] for i in range(4)]
    )
    trans = np.stack([1 - rate, rate, rate, 1 - rate], -1).reshape(4, 2, 3, 2, 2, 2)
    base = np.einsum("ihlop,itlopq->itpq", moved, trans)
    # E[O3|O2,phase], including the first switch at n+3.
    mean = np.array([1 - 2 * u.hazard(len(signs) + 3), 1.0, 0.2])[:, None] * np.array(
        [1.0, -1.0]
    )
    cov = np.einsum("ihlop,itlopq,ho->itlpq", moved, trans, mean)
    action = 1.0 - 2 * np.array(
        [[[[v, t, i // 2] for v in (0, 1)] for t in (0, 1)] for i in range(4)]
    )
    signed = 0.16 * base[:, :, None] + 0.76 * np.einsum(
        "itlpq,itvl->itvpq", cov, action
    )
    return base, 0.5 * (base[:, :, None] + signed * np.array([-1.0, 1.0]))


def direct(states, signs):
    raw = np.array(
        [
            [
                [
                    u.step(st, np.eye(2)[m], [*signs, i // 2, t]) * u.mode(st)[m]
                    for m in range(2)
                ]
                for t in (0, 1)
            ]
            for i, st in enumerate(states)
        ]
    )
    base = raw.sum((3, 4, 5))
    moved = np.stack(
        [b.advance(raw[..., m].reshape(-1, 3, 3, 2), len(signs) + 3) for m in range(2)],
        -1,
    ).reshape(raw.shape)
    rates = np.array(
        [
            [[u.rates([*signs, i // 2, t, v])[:, :, 0] for v in (0, 1)] for t in (0, 1)]
            for i in range(4)
        ]
    )
    trans = np.stack([rates, 1 - rates], -1)
    return base, np.einsum("itphloq,itvloq->itvpq", moved, trans)


def tree(base, top, channels, curve):
    # No observation from a validation service is consumed here.
    k = len(channels)
    C = channels.reshape(-1, 2)
    pq = np.einsum("itpq,jp->itjq", base, C)
    v2 = pq.sum(-1) * np.interp(pq[..., 1] / pq.sum(-1), GRID, curve)
    mass = pq @ C.T
    numerator = np.einsum("itvpq,jp,wq->itvjw", top, C, C)
    assert mass.min() > 0
    z = mass[:, :, None] * np.interp(numerator / mass[:, :, None], GRID, curve)
    by_v = z.reshape(4, 2, 2, 2 * k, k, 2).sum(-1)
    recourse = v2 + by_v.max(2).mean(-1)
    random = v2 + by_v.mean((2, 4))
    order = recourse.reshape(4, 2, k, 2).sum(-1)
    lawful = order.max(1).mean(-1)
    uniform = random.sum(2).mean(1) / k
    before = order.mean(2).max(1)
    assert np.all(lawful >= before - 1e-12) and np.all(before >= uniform - 1e-12)
    return np.stack([lawful, uniform, before])


def scores(st, signs, curve, channels, ch, lag=False, explicit=False):
    states = y.first(st, signs, ch, lag)
    v1 = np.interp(states[..., 1].sum((1, 2, 3)), GRID, curve)
    base, top = (direct if explicit else triple)(states, signs)
    assert np.min(top) > -1e-12 and np.min(base[:, :, None] - top) > -1e-12
    values = tree(base, top, channels, curve)
    return (values + v1).reshape(3, 2, 2) @ (ch @ u.mode(st))


def choose(st, signs, pack, tabs, bits, pool, method):
    note = {"live": 0, "adapt": 0, "pre": 0, "switched": 0, "early": 0}
    if method in ("short", "three", "two"):
        return y.choose(
            st, signs, pack, tabs, bits, pool, "memory" if method == "two" else method
        )[0], note
    channels = group(pack[2])
    if len(signs) >= 21:
        cfg = pack[0], pack[1], channels
        return y.choose(st, signs, cfg, tabs, bits, pool, method)[0], note
    vals = scores(
        st, signs, pack[0], channels, tabs[0].sum(2), method == "lag", method == "full"
    )[:, list(bits[:2])]
    idx = f.rank(vals[int(method == "analytic")])
    if method == "memory":
        optimal, random, before = vals
        note.update(
            live=1,
            adapt=round(1e9 * (optimal.max() - random.max())),
            pre=round(1e9 * (optimal.max() - before.max())),
            switched=int(idx != f.rank(random)),
            early=int(idx != f.rank(before)),
        )
    return idx, note


def batch(seed):
    params = x.fit(seed)
    return [x.compare(seed, k, *params, ARMS, choose, "full") for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
