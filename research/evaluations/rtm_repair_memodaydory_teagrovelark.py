"""Use the current transmission device to separate competing destinations."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_palesprucetern as fast
from rtm_repair_memodaydory_hillbanksnipe import a, calib, g, h, model, u
from rtm_repair_memodaydory_willowdawntern import stream

SEEDS = range(208501001, 208501005)


def readout(v, op, wt, views, new):
    pub = g.public(v)
    upd = v._replace(u=new)

    def choose(view, j):
        _, _, T, refs = views[j][0]
        return model.e.constrained(view, op, T, refs, wt, False)

    initial = choose(v, 0)[0]
    prior = choose(upd, 0)[0]
    _, lock = choose(upd, 3)
    S = views[3][0][2]
    carry = lock | (initial == pub) | (prior == pub)
    factors = model.e.factors(upd, op, wt)
    current = model.e.conditional(upd, factors, S, carry)
    score = model.e.expand(upd, factors, S, np.ones(len(pub), bool))
    weights = (
        fast.aggregate(upd, op, wt, S.shape[1]).transpose(1, 0, 2).reshape(len(pub), -1)
        * new[:, None]
    )
    return upd, pub, S, current, score, weights, factors


def endpoints(R):
    return np.argsort(-R.reshape(-1, R.shape[-1]), axis=1, kind="stable")[:, :2].T


def transfer(S, ab, plus, minus):
    before = S.reshape(-1, S.shape[-1])
    i = np.arange(len(before))
    left, right = ab
    old = before[i, left]
    total = old + before[i, right]
    new = (4.0 * old + total * plus) / (4.0 + plus + minus)
    out = before.copy()
    out[i, left] = new
    out[i, right] = total - new
    untouched = plus + minus == 0
    out[untouched] = before[untouched]
    return out.reshape(S.shape), out[i, left] - old


def priorities(P, weights, open_, pub, ab, S, mode="perfect", visits=None):
    left, right = ab
    T = S.reshape(-1, S.shape[-1])
    i = np.arange(len(T))
    a0, b0 = T[i, left], T[i, right]
    m = a0 + b0
    use = np.flatnonzero(open_)
    if not len(use):
        return np.zeros(len(T))
    score = P[use]
    best = score.max(1)
    partner = P.max(1)
    locked = ~open_
    partner[locked] = P[np.flatnonzero(locked), pub[locked]]
    top = np.argpartition(-score, 2, axis=1)[:, :3]
    other = np.zeros((len(score), len(T)))
    for name in top.T:
        keep = (left != name[:, None]) & (right != name[:, None])
        other = np.maximum(
            other, np.where(keep, score[np.arange(len(use)), name][:, None], 0.0)
        )
    left0 = score[:, left]
    right0 = score[:, right]
    x = weights[use]

    def value(step):
        return np.maximum(other, np.maximum(left0 + x * step, right0 - x * step))

    q = np.divide(a0, m, out=np.zeros_like(m), where=m > 0)
    if mode == "perfect":
        post = q * value(b0) + (1.0 - q) * value(-a0)
    else:
        raise ValueError(mode)
    return (np.maximum(post - best[:, None], 0.0) * partner[use ^ 1, None]).sum(0)


def ask_block(ask, F, row):
    rows = np.repeat(row, 8)
    reply = ask(F.reshape(-1, 6)[rows], rows)
    return reply.reshape(-1, 8)


def static(seed, ask, F, T, ab, P, weight, allowed, pub):
    gain = priorities(P, weight, allowed, pub, ab, T)
    ids = np.argsort(-gain, kind="stable")[:12]
    return ids, ask_block(ask, F, ids), int((gain > 1.0e-12).sum())


def random_policy(seed, ask, F, T, ab, P, weight, allowed, pub):
    ids = stream(seed, 30).choice(len(ab[0]), size=12, replace=False)
    return ids, ask_block(ask, F, ids), 0


def statistics(ids, events, n):
    r = np.repeat(ids, events.shape[1])
    signs = events.ravel()
    return tuple(np.bincount(r[signs == k], minlength=n) for k in (1, -1))


def directional(v, op, wt, views, new, req, device, seed, method, control):
    R, F, ask, replicate = device
    view, pub, S, base, P, Z, factor = readout(v, op, wt, views, new)
    ab = endpoints(R)
    lock = base == pub
    active = req & ~lock
    n = len(ab[0])
    ids, y, count = method(seed, ask, F, S, ab, P, Z, active, pub)
    other, z, _ = control(seed, replicate(), F, S, ab, P, Z, active, pub)
    same = ids == other
    np.testing.assert_array_equal(y[same], z[same])
    both = statistics(ids, y, n)

    def update(c):
        T, delta = transfer(S, ab, *c)
        np.testing.assert_allclose(T.sum(2), 1.0, atol=2.0e-12, rtol=0.0)
        assert T.min() >= -2.0e-12
        result = model.e.conditional(view, factor, T, lock)
        return T, delta, result

    T, delta, new_answer = update(both)
    chosen = np.where(lock, pub, -1)

    def guard(X):
        return model.e.legacy.guard(X, chosen, pub)[0]

    direct = guard(a.c.mix(h.project(view, op, T, True), wt))
    after = P.copy()
    for row in np.flatnonzero(delta):
        mass = Z[:, row] * delta[row]
        after[:, ab[0, row]] += mass
        after[:, ab[1, row]] -= mass
    adjusted = guard(after)
    np.testing.assert_array_equal(adjusted, new_answer)
    np.testing.assert_array_equal(direct, new_answer)
    negative = update(both[::-1])[2]
    baseline = update(statistics(other, z, n))[2]
    changed = y.copy()
    changed[0] *= -1
    data = [v.copy() for v in both]
    shift = int((y[0] == -1).sum() - (y[0] == 1).sum())
    answers = []
    for sign in (1, -1, 1):
        data[0][ids[0]] += sign * shift
        data[1][ids[0]] -= sign * shift
        expected = statistics(ids, changed if sign == 1 else y, n)
        np.testing.assert_array_equal(data, expected)
        W, _, ans = update(data)
        np.testing.assert_array_equal(W, transfer(S, ab, *expected)[0])
        answers.append(ans)
    np.testing.assert_array_equal(answers[1], new_answer)
    np.testing.assert_array_equal(answers[0], answers[2])
    pred = {
        "routed": new_answer,
        "routedirect": direct,
        "afterroute": adjusted,
        "against": negative,
        "routecontrol": baseline,
        "routeedit": answers[0],
    }
    stats = [
        int(t)
        for t in [
            len(y.ravel()),
            len(np.unique(ids)),
            count,
            (y > 0).sum(),
            (y < 0).sum(),
            len(np.intersect1d(ids, other)),
            same.sum(),
            (active & (base != new_answer)).sum(),
            (active & (answers[0] != new_answer)).sum(),
            active.sum(),
        ]
    ]
    return base, pred, stats


def trial(seed, k, trained, rate, n=256, method=static, control=random_policy):
    raw = fast.gate.rel.circuit
    take = fast.gate.observe
    report = a.c.b.a.report
    state = {}

    def circuit(s, j, old=False, regime=None):
        result = raw(s, j, old, regime)
        if not old:
            R, F, _, _, ask, _ = result

            def replicate():
                R0, F0, _, _, other, _ = raw(s, j)
                np.testing.assert_array_equal(R, R0)
                np.testing.assert_array_equal(F, F0)
                u.collect(s, R0, other)
                return other

            state["device"] = R, F, ask, replicate
        return result

    def observe(x, kind, req, v, op, wt, views, policy, call):
        out = take(x, kind, req, v, op, wt, views, policy, call)
        state["readout"] = directional(
            v, op, wt, views, out[0], req, state["device"], seed, method, control
        )
        state["req"] = req
        return out

    def score(target, groups, pred, **kw):
        if "protected" in pred:
            base, rows, stats = state["readout"]
            req = state["req"]
            np.testing.assert_array_equal(pred["protected"][req], base[req])
            for key, answer in rows.items():
                pred[key] = np.where(req, answer, pred["protected"])
            kw["info"]["destination"] = stats
            for key in ("protected", "routecontrol", "against", "routeedit"):
                kw["info"]["route" + key] = calib.paired(
                    target, groups, pred, "routed", key
                )
            assert kw["info"]["routeprotected"][3] == 0
        return report(target, groups, pred, **kw)

    with (
        patch.object(fast.gate.rel, "circuit", circuit),
        patch.object(fast.gate, "observe", observe),
        patch.object(a.c.b.a, "report", score),
    ):
        return fast.trial(seed, k, trained, rate, n)


def batch(seed):
    trained = a.c.fit(seed + 50)
    rate = fast.sensor.learn(seed)
    return [
        list(fast.gate.d.WIDTH),
        [trial(seed + 100 * k, k, trained, rate) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
