"""Short-circuit a neural mixture at inference and score full probabilities separately."""

import json

import numpy as np
import rtm_repair_memodaydory_cedartidepipit as r
from rtm_repair_memodaydory_cedartidepipit import (
    a,
    b,
    c,
    d,
    e,
    f,
    h,
    j,
    m,
    rank,
    tools,
    u,
)

SEEDS = range(280101001, 280101009)


def alpha(post, obs, model):
    raw = np.array(
        [
            1.0,
            0.5 * abs(post - j.factor(post)).sum(),
            1 - post.sum(1).max(),
            post.sum(0).min(),
            obs[4],
            (1 + obs[1]) / 2,
        ]
    )
    k = float((raw / raw.sum()) @ model[0])
    assert 0 <= k <= 1
    return k


def packet(row, known, tabs):
    ev = row[3]
    table = (tabs[:, row[2], row[7][1]] @ row[5][:4, :4]) / ev[:, :, None]
    return ev, known, table.reshape(20, 4)


def neural(x, p, weights, outside):
    b_ = d.e.b
    logits = (
        b_.external(x, p, weights)
        if outside
        else d.e.u.predict(x, p, weights, True, b_.shared)
    )
    v = np.exp(logits - logits.max(-1, keepdims=True))
    return v / v.sum(1, keepdims=True)


def confident(scores, left):
    top = np.sort(scores)
    return top[-1] - top[-2] > left + 1e-10


def partial(post, pack, weights, model, fixed=False, outside=False, stride=2):
    _, known, tabs = pack
    w = alpha(post, known[0], model)
    q = post.ravel()
    base = q @ tabs
    acc = (1 - w) * base
    if confident(acc, w):
        return rank(acc), 0, 0
    order = np.arange(20) if fixed else np.argsort(-q.round(13), kind="stable")
    x, p = d.e.atoms(known)
    dest = np.argsort(known[2])
    answers = np.empty((20, 4))
    calls = 0
    for i in range(0, 20, stride):
        which = order[i : i + stride]
        y = neural(x[which], p[which], weights[0], outside)[:, dest]
        answers[which] = y
        calls += 1
        end = i + len(which)
        acc += w * (q[which] @ y)
        if end < 20 and confident(acc, w * q[order[end:]].sum()):
            return rank(acc), end, calls
    return rank(d.mix(w, base, q @ answers)), 20, calls


def stop(post, pack, weights, model):
    primary = partial(post, pack, weights, model)
    control = partial(post, pack, weights, model, True)
    explicit = partial(post, pack, weights, model, outside=True)
    assert explicit == primary and control[0] == primary[0]
    return primary[0], [
        primary[1],
        primary[2],
        control[1],
        control[2],
        int(primary[1] == 0),
        int(primary[1] == 20),
        20 * int(primary[1] > 0),
    ]


def full(pack, weights):
    ev, known, table = pack

    def probs(**kw):
        return d.e.components(known, weights[0], True, **kw)[:, np.argsort(known[2])]

    return ev, known[0], table, probs(), probs(outside=True), probs(reverse=True)


def live(seed, k, kind, interrupt, params, weights, model, reset, reader):
    laws, initial, coef, _ = r.start(params, k)
    state = initial
    records, signs = [], []
    audit = m.Audit()
    for event in m.release(seed, k, kind, interrupt, audit):
        if reset:
            state = initial
        gm = r.marginal(state)
        pre = tools.prepare(event, laws, gm)
        act = rank(pre[-1].max(2).sum(1))
        row, known = tools.observe(event, pre, act)
        pack = packet(row, known, pre[2])
        post = e.posterior(gm, row[3])
        answer, counts = reader(post, pack, weights, model)
        signs.append(row[6])
        if not reset:
            state = r.advance(state, row[3], signs, coef, "pool")
        records.append((row, pack, post, answer, counts, state))
    assert len(records) == 24 and not any(row[1].done for row, *_ in records)
    return records


def validate(seed, k, params, weights, model, records, reset):
    _, initial, coef, external = r.start(params, k)
    logs, ref, trace, signs = [], [], [], []
    for row, pack, post, answer, counts, state in records:
        info = full(pack, weights)
        pred = h.predict(post, info, model)
        assert answer == rank(pred["memory"]) == rank(pred["direct"])
        assert abs(e.posterior(j.marginal(external), row[3]) - post).sum() < 1e-10
        p = {
            key: pred[key]
            for key in ("memory", "direct", "analytic", "erased", "opposite", "neural")
        }
        p.update(output_fixed=pred["residual"])
        logs.append((row, p))
        signs.append(row[6])
        if not reset:
            external = r.project(
                j.update(external, row[3], signs, coef, "direct"),
                np.zeros(10, dtype=int),
            )
            assert abs(r.expand(state) - external).sum() < 1e-9
        ref.append((state, p["memory"]))
        trace.append((info, row[6]))
    bad = (
        ref
        if reset
        else r.verify_path(
            initial, trace, coef, model, "pool", ref, c.pivot(seed, k) - 1
        )
    )
    return logs, ref, bad


def trial(seed, k, kind, interrupt, params, weights, model, reader=stop):
    args = seed, k, kind, interrupt, params, weights, model
    paths = [live(*args, reset, reader) for reset in (False, True)]
    tests = [
        validate(seed, k, params, weights, model, path, bool(i))
        for i, path in enumerate(paths)
    ]
    grades = [u.score(seed, k, kind, logs, bad) for logs, _, bad in tests]
    routes = {key: (0, key) for key in tests[0][0][0][1]}
    routes.update(reset=(1, "memory"), reset_table=(1, "analytic"))
    items, damage = [], []
    for n in range(24):
        frames = [logs[n] for logs, _, _ in tests]
        damage.append(rank(tests[0][1][n][1]) != rank(tests[0][2][n][1]))
        items.append(c.record(frames, routes, damage[-1], n))
    out = c.report(seed, k, kind, interrupt, items, routes, damage)
    assert out["scores"]["memory"] == grades[0]["scores"]["memory"]
    assert out["scores"]["reset"][:3] == grades[1]["scores"]["memory"][:3]
    out["ops"] = [[frame[4] for frame in path] for path in paths]
    return out


def batch(seed, idx, weights, model):
    params = j.h.fit(seed)
    return [
        trial(
            seed, k, u.KINDS[(idx + k) % 4], (idx + k) % 8 >= 4, params, weights, model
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
