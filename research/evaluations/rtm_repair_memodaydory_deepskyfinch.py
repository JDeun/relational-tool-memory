"""Spend the same probe budget to identify the current rule."""

import json

import numpy as np
import rtm_repair_memodaydory_frostwoodauk as dist
from rtm_repair_memodaydory_clearfenlark import (
    a,
    bits,
    estimate,
    initial,
    j,
    next_state,
    prior_after,
    rank,
    release,
    start_weight,
    swap,
    tools,
    u,
    v,
    validate,
)

SEEDS = range(280901001, 280901009)


def divergence(q0, q1, p):
    l = q0.sum(-1)
    h = q1.sum(-1)
    mean = (1 - p) * l + p * h

    def kl(x):
        return (x * np.log(np.maximum(x, 1e-300) / np.maximum(mean, 1e-300))).sum(1)

    values = (1 - p) * kl(l) + p * kl(h)
    assert values.min() >= -1e-12
    return np.maximum(values, 0.0)


def select(scores, q0, q1, prior, method):
    value = scores.max(2).sum(1)
    if method in ("greedy", "independent", "dependent"):
        return rank(value)
    gain = divergence(q0, q1, prior)
    if method == "least":
        gain = -gain
    valid = value >= value.max() - 0.02 if method != "information" else np.ones(3, bool)
    keep = valid & (gain >= gain[valid].max() - 1e-12)
    act = rank(np.where(keep, value, -np.inf))
    assert valid[act]
    return act


def live(events, params, k, rule, method):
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
        act = select(scores, q0, q1, prior, method)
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


def compare(seed, k, kind, interrupt, params, weights, model, bank, rules, truth, edge):
    assert len(truth) == 24 and next(iter(rules)) == "memory"
    paths = [
        live(release(seed, k, kind, interrupt, truth), params, k, rule, name)
        for name, rule in rules.items()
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


def batch(seed, idx, weights, model, bank, rate):
    params = j.h.fit(seed)
    rules = {
        "memory": rate,
        "greedy": rate,
        "information": rate,
        "least": rate,
        "independent": "independent",
        "dependent": "dependent",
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
            *dist.timetable(seed, idx, k),
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = dist.q.f.develop(seeds[0] + 30000, 4)
    before = dist.q.f.snapshot(weights)
    model = dist.q.b.reader(seeds[0] + 40000, weights)
    rate, scores = dist.calibration(seeds[0] + 50000)
    bank = dist.q.lut.catalog(weights)
    reports = [batch(s, i, weights, model, bank, rate) for i, s in enumerate(seeds)]
    assert before == dist.q.f.snapshot(weights)
    return {"version": a.version(), "batches": reports, "fit": [rate, *scores.tolist()]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
