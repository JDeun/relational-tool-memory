"""Infer whether response interpretation depends on the relationship to a scout."""

import json

import numpy as np
import rtm_repair_memodaydory_mistyfirwren as v
import rtm_repair_memodaydory_redferntern as lut
from rtm_repair_memodaydory_dawnmeadowauk import (
    Endpoint,
    ReadOnly,
    clock,
    draw,
    edges,
    g,
    m,
    query,
    r,
    t,
)
from rtm_repair_memodaydory_mistyfirwren import a, b, d, e, f, h, j, rank, tools, u

SEEDS = range(280501001, 280501009)


def release(seed, k, pattern, interrupt, truth):
    block = 4
    left_edge, right_edge = m.window(seed, block, k)
    if not interrupt:
        left_edge = 25
    turn, latest = edges(seed, k)
    first, second = a.wiring(seed)
    links = first
    cut = r.split(seed, block, k)
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    extra = a.stream(seed, 86 + block, k).random(24)
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = first if pattern == "return" else first[[0, 1, 4, 3, 2, 5]]
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = clock.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        if truth[n]:
            group = np.empty(6, dtype=int)
            group[links] = np.repeat(np.arange(2), 3)
            for index in (0, 2):
                cell = options[index].cell
                flag = int(masked[index] and group[w] == group[cell])
                keys[cell] = (keys[cell][0], mode ^ flag)
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut or (k >= 4 and n + 1 > cut and extra[n] < 0.4):
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if left_edge <= n + 1 < right_edge else prob):
            mode ^= 1


def swap(matrix, mask):
    return np.where(mask[:, None], matrix[:, ::-1], matrix)


def bits(event):
    board, scout, _, _, masked = event
    return [
        d.e.u.LINK[:, scout.cell, q.cell].astype(bool) & bool(masked[i])
        for i, q in enumerate(board.options)
    ]


def initial(params, k):
    laws, state, coef, _ = v.r.start(params, k)
    return laws, (state, state), coef


def estimate(pair, prior, ev, mask):
    left, right = map(v.r.marginal, pair)
    aligned = swap(right, mask)
    l0, l1 = float((left * ev).sum()), float((aligned * ev).sum())
    assert min(l0, l1) > 0
    w = prior * l1 / ((1 - prior) * l0 + prior * l1)
    post = e.posterior((1 - prior) * left + prior * aligned, ev)
    alt = (1 - w) * e.posterior(left, ev) + w * e.posterior(aligned, ev)
    assert abs(alt - post).sum() < 1e-10
    return post, alt, w, (l0, l1)


def next_state(pair, ev, mask, signs, coef):
    return tuple(
        v.r.advance(st, obs, signs, coef, "pool")
        for st, obs in zip(pair, (ev, swap(ev, mask)), strict=True)
    )


def start_weight(rule):
    return {"independent": 0.0, "dependent": 1.0}.get(rule, 0.5)


def prior_after(rule, w):
    return start_weight(rule) if isinstance(rule, str) else rule + (1 - 2 * rule) * w


def live(events, params, k, rule):
    laws, states, coef = initial(params, k)
    prior = start_weight(rule)
    records, signs = [], []
    for event in events:
        p0, p1 = map(v.r.marginal, states)
        masks = bits(event)
        prepared = tools.prepare(event, laws, p0)
        tabs, pool, q0 = prepared[2], prepared[4], prepared[5]
        q1 = np.stack(
            [
                j.votes(tabs[:, i_ : i_ + 1], pool, swap(p1, ms))[0]
                for i_, ms in enumerate(masks)
            ]
        )
        scores = (1 - prior) * q0 + prior * q1
        act = rank(scores.max(2).sum(1))
        row, known = tools.observe(event, prepared, act)
        pack = v.packet(row, known, tabs)
        mask = masks[act]
        post, alt, w, like = estimate(states, prior, row[3], mask)
        signs.append(row[6])
        if rule != "reset":
            states = next_state(states, row[3], mask, signs, coef)
        records.append((row, pack, mask, post, alt, w, like, states))
        prior = prior_after(rule, w)
    assert len(records) == 24 and not any(q[0][1].done for q in records)
    return records


def mapped(pack, bank):
    _, known, table = pack
    _, _, inv = lut.group(known)
    net = bank[tuple(known[0][1:])][inv][:, np.argsort(known[2])]
    return table, net


def predict(post, pack, bank, model):
    table, net = mapped(pack, bank)
    return d.mix(
        v.alpha(post, pack[1][0], model), post.ravel() @ table, post.ravel() @ net
    )


def replay(records, params, k, model, rule, info, flip):
    _, states, coef = initial(params, k)
    prior = start_weight(rule)
    signs, out = [], []
    for n, ((row, _, mask, *_), entry) in enumerate(zip(records, info, strict=True)):
        post, _, w, _ = estimate(states, prior, row[3], mask)
        p = h.predict(post, entry, model)["memory"]
        signs.append(row[6] ^ int(n == flip))
        states = next_state(states, row[3], mask, signs, coef)
        out.append((states, p, w))
        prior = prior_after(rule, w)
    return out


def validate(records, seed, params, k, weights, model, bank, rule, main):
    logs, info, ref = [], [], []
    for row, pack, mask, post, alt, w, _, states in records:
        ans = predict(post, pack, bank, model)
        if main:
            entry = v.full(pack, weights)
            info.append(entry)
            preds = h.predict(post, entry, model)
            direct = h.predict(alt, entry, model)["direct"]
            assert abs(ans - preds["memory"]).max() < 1e-11 and rank(ans) == rank(
                preds["memory"]
            )
            assert abs(ans - direct).max() < 1e-10 and rank(ans) == rank(direct)
            ps = {
                key: preds[key]
                for key in ("memory", "analytic", "erased", "opposite", "neural")
            }
            ps.update(direct=direct, output_fixed=preds["residual"])
            ref.append((states, ps["memory"], w))
        else:
            ps = {"memory": ans, "direct": ans}
        logs.append((row, ps))
    if not main:
        return logs, [(None, p["memory"]) for _, p in logs]
    pivot = v.c.pivot(seed, k) - 1
    bad = replay(records, params, k, model, rule, info, pivot)
    for flip in (None, pivot, None):
        checked = replay(records, params, k, model, rule, info, flip)
        for (s, p, w), (ss, pp, ww) in zip(
            checked, ref if flip is None else bad, strict=True
        ):
            assert all(
                v.r.fingerprint(l) == v.r.fingerprint(o)
                for l, o in zip(s, ss, strict=True)
            )
            assert p.tobytes() == pp.tobytes() and w == ww
    return logs, [(s, p) for s, p, w in bad]


def compare(seed, k, kind, interrupt, params, weights, model, bank, rules, truth, edge):
    assert len(truth) == 24 and next(iter(rules)) == "memory"
    paths = [
        live(release(seed, k, kind, interrupt, truth), params, k, rule)
        for rule in rules.values()
    ]
    checked = [
        validate(path, seed, params, k, weights, model, bank, rule, i == 0)
        for i, (path, rule) in enumerate(zip(paths, rules.values(), strict=True))
    ]
    assert all(not row[1].done for logs, _ in checked for row, _ in logs)
    graded = [u.score(seed, k, kind, logs, bad) for logs, bad in checked]
    routes = {key: (0, key) for key in checked[0][0][0][1]}
    routes.update({name: (i, "memory") for i, name in enumerate(rules) if i})
    items, damage = [], []
    for n in range(24):
        frames = [logs[n] for logs, _ in checked]
        damage.append(rank(frames[0][1]["memory"]) != rank(checked[0][1][n][1]))
        items.append(v.c.record(frames, routes, damage[-1], n))
    ans = v.c.report(seed, k, kind, interrupt, items, routes, damage)
    for i, name in enumerate(rules):
        assert ans["scores"][name][:3] == graded[i]["scores"]["memory"][:3]
    confidence = {
        name: [
            float(event[5] if mode else 1 - event[5])
            for mode, event in zip(truth, path, strict=True)
        ]
        for name, path in zip(rules, paths, strict=True)
    }
    ans["belief"] = {
        "start": truth[0],
        "edge": edge,
        "prob": confidence,
        "back": a.summary(items[edge[1] :], tuple(routes))["scores"],
    }
    return ans


def schedule(idx, k):
    return int((idx // 4) ^ (k % 2))


def batch(seed, idx, weights, model, bank):
    params = j.h.fit(seed)
    rules = {
        "memory": 0.0,
        "independent": "independent",
        "dependent": "dependent",
        "reset": "reset",
    }
    return [
        compare(
            seed,
            k,
            u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            params,
            weights,
            model,
            bank,
            rules,
            [schedule(idx, k)] * 24,
            (0, 0),
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    reports = [batch(s, i, weights, model, bank) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {"version": a.version(), "batches": reports}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
