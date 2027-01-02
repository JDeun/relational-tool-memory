"""Apply a learned signed residual and certify normalized logits on sparse candidates."""

import json

import numpy as np
import rtm_repair_memodaydory_brightfirwren as shift
import rtm_repair_memodaydory_frostedelmgull as net
import rtm_repair_memodaydory_hazelbaydove as coarse
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d, g, h, t

SEEDS = range(195301001, 195301005)


def contrast(R, P):
    return (P - R).sum((0, 1)) / ((P + R).sum((0, 1)) + 1.0e-6)


def normalize(P):
    x = P - 1.0 / P.shape[-1]
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1.0e-6)


def fit(seed, k, params):
    R, flag, Y = shift.device(seed, k, True, 0.1)
    P = shift.predict(R, flag, params)
    feature = contrast(R, P)
    z = normalize(P)
    x = np.stack([feature * z, np.broadcast_to(feature, z.shape)], -1).reshape(-1, 2)
    return np.linalg.solve(x.T @ x + np.eye(2), x.T @ (normalize(Y) - z).ravel()).clip(
        -0.25, 0.25
    )


def full(scores, gain, bias):
    P = scores / scores.sum(1, keepdims=True)
    y = normalize(P) * gain + bias
    return g.vote(np.exp(y - y.max(1, keepdims=True)))


def certificate(ids, V, cap, gain, bias):
    n = len(ids)
    M = len(gain)
    # Count a repeated destination only once in the norm bounds.
    order = ids.argsort(1)
    sorted_ids = np.take_along_axis(ids, order, axis=1)
    unique = np.ones_like(ids, bool)
    unique[:, 1:] = sorted_ids[:, 1:] != sorted_ids[:, :-1]
    keep = np.empty_like(unique)
    np.put_along_axis(keep, order, unique, axis=1)
    size = M - keep.sum(1)
    tail = (1.0 - (V * keep[:, None, :]).sum(2)).clip(0.0, 1.0)
    low = (np.square(V.min(1)) * keep).sum(1) + tail.min(1) ** 2 / np.maximum(size, 1)
    high = ((np.square(V) * keep[:, None, :]).sum(2) + tail * cap).max(1)
    s0 = np.sqrt(1.0e-6 + np.maximum(0.0, low - 1.0 / M - 1.0e-12) / M)
    s1 = np.sqrt(1.0e-6 + np.maximum(0.0, high - 1.0 / M + 1.0e-12) / M)
    assert (s0 <= s1 + 1.0e-11).all()
    score = (V - 1.0 / M) * gain[ids][:, None, :]
    row = np.arange(n)
    pick = (score.mean(1) / s1[:, None] + bias[ids]).argmax(1)
    col = ids[row, pick]
    leader = score[row, :, pick]
    gap = (leader[:, :, None] - score).min(1)
    bound = (
        np.minimum(gap / s0[:, None], gap / s1[:, None]) + bias[col, None] - bias[ids]
    )
    bound[ids == col[:, None]] = np.inf
    outside = np.maximum.reduce(
        [np.maximum(-u / M, u * (cap - 1.0 / M)) for u in (gain.min(), gain.max())]
    )
    q = (leader - outside).min(1)
    worst = np.minimum(q / s0, q / s1) + bias[col] - bias.max()
    delta = np.minimum(bound.min(1), np.where(size > 0, worst, np.inf))
    return col, coarse.pair(
        -np.expm1(-np.maximum(0.0, delta - 1.0e-9)) > 2.0e-12 * M * M
    )


def choose(state, v, S, wt, gain, bias, second):
    ids, support, tail = state[3:]
    lead, z, val, upper, miss = coarse.first(state, v, wt)
    row = np.arange(len(ids))
    other = 1 - lead
    alt = support[other, row]
    rem = tail[other, row]
    V = val[:, None, :] + miss[:, None, None] * alt
    cap = upper[:, None] + miss[:, None] * rem
    ans, done = certificate(ids, V, cap, gain, bias)
    todo = ~done
    b = coarse.activate(state, other, todo) * miss[:, None]
    wide = todo.copy()
    if second and todo.any():
        actual = val[todo] + np.einsum("ij,ijk->ik", b[todo], alt[todo])
        outside = upper[todo] + (b[todo] * rem[todo]).sum(1)
        pred, ok = certificate(
            ids[todo], actual[:, None, :], outside[:, None], gain, bias
        )
        wide[todo] = ~ok
        ans[todo] = pred
    if wide.any():
        block = np.empty((2, len(ids), 5))
        block[lead, row] = z
        block[other, row] = b
        vv = d.e.subset(v, wide)
        scores = sum(
            (block[:, wide, j, None] * S[:, vv.labels[:, j]]).sum(0) for j in range(5)
        )
        scores[np.arange(len(vv.u)), g.public(vv)] += 1.0 - vv.u
        ans[wide] = full(scores, gain, bias)
    return ans, done, wide, lead


def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req, second, signal):
    op = trained[1][2]
    bank = coarse.prepare(v, S, net.fit(seed, op, factor=True))
    beta = fit(seed, k, shift.fit(seed, k))
    r = signal
    gain = 1 + beta[0] * r
    bias = beta[1] * r
    paths = h.project(v, op, S, True)
    states = []
    for flip in (False, True, False, True):
        wt = m.weights(t.edit(w) if flip else w, coef, act, y)
        result = choose(bank, v, S, wt, gain, bias, second)
        raw = a.c.mix(paths, wt)
        ref = full(raw, gain, bias)
        np.testing.assert_array_equal(result[0], ref)
        if not flip:
            pred.update(
                signed=result[0],
                signed_full=ref,
                neutral=full(raw, gain * 0 + 1, bias * 0),
                against=full(raw, 2 - gain, -bias),
            )
        states.append(result)
    for first, last in zip(states[:2], states[2:]):
        for x, z in zip(first, last):
            np.testing.assert_array_equal(x, z)
    ans, done, wide, lead = states[0]
    after, done2, wide2, lead2 = states[1]
    return {
        "weight": beta.tolist(),
        "signed": [
            int((mask & req).sum())
            for mask in (
                done,
                done2,
                wide,
                wide2,
                lead != lead2,
                ans != after,
                ans != pred["neutral"],
            )
        ],
    }


def trial(seed, k, trained, n=256, second=False):
    cache = []

    def builder(seed, k):
        S, law, others = shift.build(seed, k)
        cache.append(contrast(others["plain"], S))
        return S, law, others

    def diagnostic(*args):
        return inspect(*args, second, cache[0])

    return m.trial(seed, k, trained, n, diagnostic=diagnostic, builder=builder)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
