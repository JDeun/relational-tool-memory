"""Use the first outcome when deciding whether to probe the peer."""

import json
from copy import copy

import numpy as np
import rtm_repair_memodaydory_stonecreekauk as cal
from rtm_repair_memodaydory_firharborlark import f, g, h, s, t
from rtm_repair_memodaydory_stonecreekauk import a, base, d

SEEDS = range(189901001, 189901005)


def setup(seed, n):
    rng = np.random.default_rng(seed + 11000)
    fee = np.repeat(rng.choice([0.0015, 0.0075], n), 2)
    fail = np.repeat(rng.choice([0.0, 0.20], n), 2)
    return fee, fail


def chance(seed, n, rate=0.75):
    return np.repeat(np.random.default_rng(seed + 8000).random(n) < rate, 2)


def probability(w, coef, paths, fail):
    rows = a.h.channel(w, coef, "memory")
    n = len(w.d)

    def distribution(j, sign):
        return a.c.mix(paths, a.c.weights(rows, np.full(n, j), np.full(n, sign)))

    root = distribution(0, 0)
    den = root.sum(1)
    best = root.max(1) / den
    prob = np.empty((n, 3, 3))
    val = np.empty_like(prob)
    for j in range(3):
        for i, sign in enumerate([-1, 1]):
            p = distribution(j, sign)
            val[:, j, i] = p.max(1) / p.sum(1)
            prob[:, j, i] = (1 - fail) * 0.5 * p.sum(1) / den
        prob[:, j, 2] = fail
        val[:, j, 2] = best
    assert abs(prob.sum(2) - 1).max() < 2e-12
    return best, prob, val


def plan(stats, allowed, fee, rule):
    r, p, v = stats
    peer = np.arange(len(r)) ^ 1
    delta = (p * v).sum(2) - r[:, None]
    ix = np.argmax(delta, axis=1)
    best = delta.max(1)
    if rule == "single":
        return np.where(allowed & (best > fee), ix, 3), None
    if rule == "fixed":
        left = r[::2]
        right = r[1::2]
        x, y = (
            np.where(allowed, best, -np.inf)[::2],
            np.where(allowed, best, -np.inf)[1::2],
        )
        i, j = fee[::2], fee[1::2]
        both = np.where(
            allowed[::2] & allowed[1::2],
            (left + best[::2]) * (right + best[1::2]) - i - j,
            -np.inf,
        )
        act = np.argmax(
            np.stack(
                [left * right, (left + x) * right - i, (right + y) * left - j, both]
            ),
            axis=0,
        )
        return np.where(
            (np.repeat(act, 2) & np.tile([1, 2], len(left))) > 0, ix, 3
        ), None
    extra = np.where(
        allowed[peer, None, None],
        np.maximum(0, v * best[peer, None, None] - fee[peer, None, None]),
        0,
    )
    net = (p * (v * r[peer, None, None] + extra)).sum(2) - fee[:, None]
    net[~allowed] = -np.inf
    gain = net.reshape(-1, 6)
    choice = gain.argmax(1)
    first = np.repeat(gain.max(1) > r[::2] * r[1::2] + 1e-14, 2) & (
        np.arange(len(r)) % 2 == np.repeat(choice // 3, 2)
    )
    return np.where(first, np.repeat(choice % 3, 2), 3), (v, best, ix)


def follow(first, value, allowed, fee, policy):
    if policy is None:
        return np.full_like(first, 3)
    v, best, ix = policy
    peer = np.arange(len(first)) ^ 1
    branch = np.where(value == 0, 2, (value > 0).astype(int))
    conf = v[np.arange(len(first)), np.minimum(first, 2), branch]
    return np.where((first[peer] < 3) & allowed & (conf[peer] * best > fee), ix, 3)


def ask(seed, probe, allowed, fee, fail, stats, rule, sign):
    first, policy = plan(stats, allowed, fee, rule)
    miss = np.random.default_rng(seed + 9000).random(len(first)) < fail

    def run(loc):
        if not (loc < 3).any():
            return np.zeros(len(loc))
        received = base.delayed(copy(probe), loc, 0.52 * sign, 0.65 * sign)
        return np.where(miss, 0.0, received)

    v = run(first)
    second = follow(first, v, allowed, fee, policy)
    assert not ((first < 3) & (second < 3)).any()
    act = np.minimum(first, second)
    assert not ((act < 3) & ~allowed).any()
    return act, v + run(second), int((second < 3).sum())


def trial(seed, k, trained, n=256, mode="pair", protect=None, initial=None):
    est = cal.select(cal.portfolio(seed, k), trained)["memory"]
    fee, fail = setup(seed, n)
    R, law = base.table(seed, k)
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    w, u, _p, _rows, q = st
    safe = f.certificate(u, R)
    active = t.active(u, task.size)
    probe = copy(task)
    now = ~safe if initial is None else initial(st, safe, fee, fail, est)
    ctx, v, r = s.finish(task, trained, st, np.where(now, q, 3))
    first, err = h.evaluate(ctx, v, r, trained, R)
    frozen = first["memory"].copy()
    req = chance(seed, n)
    S, law2 = d.graph(seed + 12000, k, 0.12)
    paths = h.project(v, trained[1][2], S)
    allowed = req & active & ~now & ~f.certificate(u, S)
    stats = probability(w, est, paths, fail)
    info = {}
    sign = cal.regime(seed)

    def run(rule):
        loc, z, second = ask(seed, probe, allowed, fee, fail, stats, rule, sign)
        take = loc < 3
        assert not (take & (ctx[1] < 3)).any()
        act = np.minimum(ctx[1], loc)
        cost = int(np.rint(fee[act < 3].sum() * 10000))
        info["calls_" + rule] = [
            int(take.sum()),
            second,
            int((take & (z == 0)).sum()),
            cost,
        ]
        return act, np.where(take, z, ctx[2]), base.merge(trained[0], est, take)

    act, y, coef = run(mode)
    pred, err2 = base.evaluate(w, act, y, v, trained, S, coef)
    for rule in ("single", "fixed", "pair"):
        if rule == mode:
            pred[rule] = pred["memory"]
            continue
        ip, z0, c0 = run(rule)
        post = a.c.weights(a.h.channel(w, c0, "memory"), np.minimum(ip, 2), z0)
        pred[rule] = g.vote(a.c.mix(paths, post))
    pred["unavailable"] = g.vote(a.c.mix(paths, r))
    np.testing.assert_array_equal(first["memory"], frozen)
    orig = d.job(seed, k, n)
    alt, v0, early = s.finish(orig, trained, s.start(orig, trained), q)
    x = h.project(v0, trained[1][2], R)
    pred["full"] = g.vote(a.c.mix(paths, early))
    for flip in (False, True):
        rec = t.edit(w) if flip else w
        key = "after" if flip else "memory"
        np.testing.assert_array_equal(
            g.vote(a.c.mix(x, t.state(alt, trained, rec))), first[key]
        )
    if protect is not None:
        protect(pred, v, w, coef, act, y, paths, trained)
    out = {key: np.where(req, z, first.get(key, frozen)) for key, z in pred.items()}
    info.update(
        route=a.a.counts(act),
        timing=[
            int(active.sum()),
            int((ctx[1] < 3).sum()),
            int((act < 3).sum() - (ctx[1] < 3).sum()),
            int((act < 3).sum()),
        ],
        fees=[
            int(np.rint(fee[active].sum() * 10000)),
            int(np.rint(fee[ctx[1] < 3].sum() * 10000)),
            int(req.sum() // 2),
        ],
    )
    target = np.where(
        req, h.target(task, seed + 12000, law2), h.target(task, seed, law)
    )
    assert max(err, err2) < 2e-12
    return a.c.b.a.report(
        target,
        task._episode.task._type,
        out,
        error=max(err, err2),
        info=info,
        changed=int((out["memory"] != out["recent"]).sum()),
        conflict=int((out["memory"] != out["none"]).sum()),
    )


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
