"""Select wiring contexts before transition and verify against a dense projection."""

import json

import numpy as np
import rtm_repair_memodaydory_crystalfernauk as c
from rtm_repair_memodaydory_crystalfernauk import (
    a,
    b,
    d,
    e,
    f,
    h,
    j,
    m,
    rank,
    tools,
    u,
    z,
)

SEEDS = range(278501001, 278501009)


def start(params, k):
    laws, full, coef = j.prepare(params, k % 2)
    block = j.b.start(params[1])
    mass = full.reshape(10, -1).sum(1)
    state = mass, np.zeros(10, dtype=np.int64), block[0][None], block[1].sum(-1)[None]
    assert sum(x.size for x in state[2:]) == 864
    assert abs(expand(state) - full).sum() < 1e-10
    return laws, state, coef, full


def ratio(mass, slot):
    return mass / np.bincount(slot, weights=mass)[slot]


def modes(state):
    w, slot, on, off = state
    frac = ratio(w, slot)[:, None]
    return (
        np.column_stack(
            [on.reshape(len(on), -1, 2).sum(1), off.reshape(len(off), -1).sum(1)]
        )[slot]
        * frac
    )


def marginal(state):
    p = modes(state)
    return p[:, :2] + 0.5 * p[:, 2:]


def expand(state):
    mass, slot, on, off = state
    dense = z.expand((on, off))
    return dense[slot] * ratio(mass, slot).reshape((10,) + (1,) * (dense.ndim - 1))


def split(post, rule):
    w = post.sum(1)
    order = np.argsort(-w.round(9), kind="stable")
    if callable(rule):
        k = rule(post, order)
    elif rule == "pool":
        k = 0
    elif rule == "dense":
        return np.arange(10)
    else:
        k = 2 if w[order[:2]].sum() >= 0.75 else 4
        if rule == "reverse":
            order = order[::-1]
    slot = np.full(10, k, dtype=np.int64)
    slot[order[:k]] = np.arange(k)
    return slot


def compact(state, ev, slot, prob):
    w, prev, on, off = state
    kernel = np.zeros((int(slot.max()) + 1, len(on), 2))
    np.add.at(kernel, (slot, prev), ev * ratio(w, prev)[:, None] / prob)
    return np.einsum("rsm,s...m->r...m", kernel, on), np.einsum(
        "rsm,s...->r...m", kernel, off
    )


def advance(state, ev, signs, coef, rule):
    detail = modes(state)
    gm = detail[:, :2] + 0.5 * detail[:, 2:]
    prob = (gm * ev).sum()
    post = detail * np.column_stack([ev, ev.mean(1)]) / prob
    slot = split(post, rule)
    active, passive = compact(state, ev, slot, prob)
    strength = (gm * ev).sum(0) / gm.sum(0)
    x = np.array(
        [
            1.0,
            2 * state[2].sum() - 1,
            2 * active.sum() - 1,
            abs(strength[0] - strength[1]) / strength.sum(),
        ]
    )
    loss, gain = 1 / (1 + np.exp(-coef @ x))
    n = len(signs)
    on = z.flow((1 - loss) * active + gain * 0.5 * passive, n)
    off = z.flow(loss * active.sum(-1) + (1 - gain) * passive.mean(-1), n)
    rates = j.l.RATES
    flip = np.stack(
        [
            rates[:, [signs[-1 - t], 1 - signs[-1 - t]]]
            if n > t
            else np.repeat(rates.mean(1, keepdims=True), 2, axis=1)
            for t in range(3)
        ],
        axis=1,
    )
    p = flip[None, :, None, :, :, None]
    on = on * (1 - p) + on[..., ::-1] * p

    def move(y):
        size = np.bincount(slot).reshape((-1,) + (1,) * (y.ndim - 1))
        return 0.96 * y + 0.004 * size * y.sum(0)

    result = 0.96 * post.sum(1) + 0.004, slot, move(on), move(off)
    assert abs(marginal(result).sum() - 1) < 1e-10
    return result


def project(full, slot):
    groups = []
    for g in range(int(slot.max()) + 1):
        groups.append(full[slot == g].sum(0))
    w = full.reshape(10, -1).sum(1)
    return np.stack(groups)[slot] * ratio(w, slot).reshape(
        (10,) + (1,) * (full.ndim - 1)
    )


def fingerprint(state):
    return tuple(x.tobytes() for x in state)


def read(state, info, model):
    return h.predict(e.posterior(marginal(state), info[0]), info, model)


def replay(initial, trace, coef, model, rule, flip):
    state = initial
    signs, out = [], []
    for n, (info, bit) in enumerate(trace):
        p = read(state, info, model)["memory"]
        signs.append(bit ^ int(n == flip))
        state = advance(state, info[0], signs, coef, rule)
        out.append((state, p))
    return out


def equal(left, right):
    for (st, p), (sr, q) in zip(left, right, strict=True):
        assert fingerprint(st) == fingerprint(sr) and p.tobytes() == q.tobytes()


def verify_path(initial, trace, coef, model, rule, ref, pivot):
    bad = replay(initial, trace, coef, model, rule, pivot)
    for flip in (None, pivot, None):
        equal(
            replay(initial, trace, coef, model, rule, flip),
            ref if flip is None else bad,
        )
    return bad


def live(
    seed,
    k,
    kind,
    interrupt,
    params,
    weights,
    model,
    rule,
    verify=False,
    repair=verify_path,
):
    laws, initial, coef, full = start(params, k)
    state = initial
    signs, trace, logs, ref = [], [], [], []
    audit = m.Audit()
    count = small = peak = 0
    err = 0.0
    for event in m.release(seed, k, kind, interrupt, audit):
        pre = tools.prepare(event, laws, marginal(state))
        act = rank(pre[-1].max(2).sum(1))
        row, known = tools.observe(event, pre, act)
        info = d.inputs(row, pre[2], known, weights)
        p = read(state, info, model)
        direct = p["direct"]
        if verify:
            gm = j.marginal(full)
            q = j.votes(pre[2], pre[4], gm, True)
            assert abs(q - pre[-1]).max() < 1e-10 and rank(q.max(2).sum(1)) == act
            direct = h.predict(e.posterior(gm, row[3]), info, model)["direct"]
            assert abs(direct - p["memory"]).max() < 1e-10 and rank(direct) == rank(
                p["memory"]
            )
        pred = {
            key: p[key]
            for key in ("memory", "analytic", "erased", "opposite", "neural")
        }
        pred.update(direct=direct, output_fixed=p["residual"])
        logs.append((row, pred))
        trace.append((info, row[6]))
        signs.append(row[6])
        state = advance(state, row[3], signs, coef, rule)
        if verify:
            full = project(j.update(full, row[3], signs, coef, "direct"), state[1])
            err = max(err, float(abs(expand(state) - full).sum()))
            assert err < 1e-9
        ref.append((state, p["memory"]))
        count += len(state[2])
        small += int(len(state[2]) == 3)
        peak = max(peak, sum(v.nbytes for v in state))
    bad = (
        repair(initial, trace, coef, model, rule, ref, c.pivot(seed, k) - 1)
        if verify
        else ref
    )
    return {
        "logs": logs,
        "ref": ref,
        "bad": bad,
        "cost": [count, small, peak, err],
        "trace": trace,
    }


def compare(
    seed, k, kind, interrupt, params, weights, model, rules, repair=verify_path
):
    paths = [
        live(seed, k, kind, interrupt, params, weights, model, rule, i == 0, repair)
        for i, rule in enumerate(rules.values())
    ]
    assert all(not row[1].done for path in paths for row, _ in path["logs"])
    grades = [u.score(seed, k, kind, path["logs"], path["bad"]) for path in paths]
    routes = {
        key: (0, key)
        for key in (
            "memory",
            "direct",
            "erased",
            "opposite",
            "neural",
            "analytic",
            "output_fixed",
        )
    }
    routes.update({name: (i, "memory") for i, name in enumerate(rules) if i > 0})
    main = paths[0]
    items, damage = [], []
    for n in range(24):
        frames = [path["logs"][n] for path in paths]
        damage.append(rank(main["ref"][n][1]) != rank(main["bad"][n][1]))
        items.append(c.record(frames, routes, damage[-1], n))
    ans = c.report(seed, k, kind, interrupt, items, routes, damage)
    for i, key in enumerate(rules):
        assert ans["scores"][key][:3] == grades[i]["scores"]["memory"][:3]
    ans["cost"] = {key: path["cost"] for key, path in zip(rules, paths, strict=True)}
    return ans


def batch(seed, idx, weights, model):
    params = j.h.fit(seed)
    rules = {"memory": "adaptive", "dense": "dense", "pool": "pool", "low": "reverse"}
    return [
        compare(
            seed,
            k,
            u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            params,
            weights,
            model,
            rules,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    reports = [batch(s, i, weights, model) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {"version": a.version(), "batches": reports}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
