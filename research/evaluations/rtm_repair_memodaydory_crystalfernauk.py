"""Compare paired requests for distinct cells and repair a previous action sign."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnmeadowauk as m
from rtm_repair_memodaydory_dawnmeadowauk import a, b, d, e, f, h, j, rank, tools, u, z

SEEDS = range(278101001, 278101009)


def pivot(seed, k):
    return int(a.stream(seed, 102, k).integers(8, 21))


def values(votes):
    v = votes.max(2).sum(1)
    assert v[0] == v[1] and rank(v) in (0, 2)
    return v[[0, 2]]


def gap(x):
    return float(x[1] - x[0])


def probe(event, pre, n, state, earlier, external, signs, ev, coef):
    changed = signs[:-1] + [1 - signs[-1]]
    damaged = z.advance(earlier, ev, changed, coef)
    forward = j.update(external, ev, signs, coef, "direct")
    backward = j.update(external, ev, changed, coef, "direct")
    assert abs(z.expand(state) - forward).sum() < 1e-10
    assert abs(z.expand(damaged) - backward).sum() < 1e-10
    original = values(pre[-1])
    wrong = values(j.votes(pre[2], pre[4], z.marginal(damaged)))
    ref = [
        values(j.votes(pre[2], pre[4], j.marginal(s), True))
        for s in (forward, backward)
    ]
    for v, r in zip((original, wrong), ref, strict=True):
        assert max(abs(v - r)) < 1e-11 and rank(v) == rank(r)
    delta = gap(original) - gap(wrong)
    error = abs(delta - gap(ref[0]) + gap(ref[1]))
    assert error < 1e-10
    gm = z.marginal(state)
    equal = int(event[3][0] == event[3][2])
    x = np.array(
        [
            1.0,
            event[0].flag,
            event[4][2],
            equal,
            n / 24,
            gap(original),
            original.mean(),
            state[0].sum(),
            gm.sum(0).min(),
            gm.sum(1).max(),
            0.5 * abs(gm - j.factor(gm)).sum(),
            delta,
        ]
    )
    return {"x": x, "values": original, "wrong": wrong, "err": error, "same": equal}


def run(
    seed, k, kind, interrupt, params, weights, model, arm, verify=True, select=None
):
    laws, initial, coef = z.start(params, k % 2)
    state = initial
    full = j.prepare(params, k % 2)[1] if verify else None
    t = pivot(seed, k)
    signs, trace, logs, ref = [], [], [], []
    audit = m.Audit()
    for n, event in enumerate(m.release(seed, k, kind, interrupt, audit)):
        gm = z.marginal(state)
        pre = tools.prepare(event, laws, gm)
        act = rank(values(pre[-1]))
        if n == t:
            detail = probe(
                event,
                pre,
                n,
                state,
                ref[n - 2][0],
                z.expand(ref[n - 2][0]),
                signs,
                trace[-1][0][0],
                coef,
            )
            if select is not None:
                arm = select(detail)
            assert arm in (0, 1)
            act = arm
        row, known = tools.observe(event, pre, 2 * act)
        info = d.inputs(row, pre[2], known, weights)
        p = h.predict(e.posterior(gm, info[0]), info, model)
        direct = p["direct"]
        if verify:
            ext = j.marginal(full)
            q = j.votes(pre[2], row[5], ext, True)
            assert abs(q - pre[-1]).max() < 1e-11 and rank(values(q)) == rank(
                values(pre[-1])
            )
            direct = h.predict(e.posterior(ext, info[0]), info, model)["direct"]
        assert abs(p["memory"] - direct).max() < 1e-11 and rank(p["memory"]) == rank(
            direct
        )
        pred = {
            key: p[key]
            for key in ("memory", "analytic", "erased", "opposite", "neural")
        }
        pred.update(direct=direct, output_fixed=p["residual"])
        logs.append((row, pred))
        signs.append(row[6])
        trace.append((info, row[6]))
        state = z.advance(state, row[3], signs, coef)
        if verify:
            full = j.update(full, row[3], signs, coef, "direct")
            assert abs(z.expand(state) - full).sum() < 1e-10
        ref.append((state, p["memory"], gm.sum(0)))
    bad = m.check(trace, initial, coef, model, ref, t - 1) if verify else ref
    return {
        "logs": logs,
        "ref": ref,
        "bad": bad,
        "detail": detail,
        "when": t,
        "arm": arm,
        "audit": audit,
        "trace": trace,
    }


def grade(seed, k, kind, path):
    return u.score(seed, k, kind, path["logs"], [(s, p) for s, p, _ in path["bad"]])


def record(frames, routes, broken, n):
    hits, actions, out, stats = {}, {}, {}, {}
    goal = frames[0][0][1].checked
    for row, _ in frames:
        assert row[1].checked == goal and row[0] == frames[0][0][0]
    for key, (branch, reader) in routes.items():
        row, preds = frames[branch]
        p = preds[reader]
        guess = row[4][rank(p)]
        hits[key] = [int(x == y) for x, y in zip(guess, goal, strict=True)]
        actions[key] = row[2]
        out[key] = guess
        stats["brier_" + key] = round(
            1e9 * float(((p - np.eye(4)[row[4].index(goal)]) ** 2).sum())
        )
    stats.update(
        revision=int(n in (6, 12, 18)), changed=int(n in (6, 12, 18) and broken)
    )
    return hits, actions, out, stats


def report(seed, k, kind, interrupt, items, routes, damage):
    edge, last = u.edges(seed, k)

    def part(sub):
        return a.summary(sub, tuple(routes))

    ans = part(items)
    ans.update(
        kind=kind,
        interrupt=interrupt,
        damaged_answers=sum(damage),
        first=part(items[:edge]),
        middle=part(items[edge:last]),
        last=part(items[last:]),
        early=part(items[last : last + 4]),
    )
    return ans


def basic(detail):
    return {"main": rank(detail["values"])}


def compare(seed, k, kind, interrupt, params, weights, model, policy=basic):
    locked = {}

    def pick(detail):
        locked.update(policy(detail))
        return 0

    args = seed, k, kind, interrupt, params, weights, model
    paths = [run(*args, 0, select=pick), run(*args, 1)]
    left, right = paths
    t = left["when"]
    det = left["detail"]
    assert np.array_equal(det["x"], right["detail"]["x"])
    assert all(not row[1].done for path in paths for row, _ in path["logs"])
    separate = [grade(seed, k, kind, path) for path in paths]
    modes = [path["audit"].read() for path in paths]
    base = rank(det["values"])
    main = locked["main"]
    routes = {
        key: (main, key) for key in ("memory", "direct", "erased", "opposite", "neural")
    }
    routes.update(
        analytic=(base, "analytic"),
        output_fixed=(base, "output_fixed"),
        default_reader=(base, "memory"),
        first_check=(0, "memory"),
        third_check=(1, "memory"),
        damaged_choice=(rank(det["wrong"]), "memory"),
        chosen_table=(main, "analytic"),
    )
    routes.update({key: (v, "memory") for key, v in locked.items() if key != "main"})
    items, damage = [], []
    for n in range(24):
        frames = [path["logs"][n] for path in paths]
        r, s = [v[0] for v in frames]
        if n <= t:
            assert modes[0][n] == modes[1][n] and r[7][0] == s[7][0]
        if n < t:
            assert (
                r[2] == s[2]
                and r[7] == s[7]
                and np.array_equal(frames[0][1]["memory"], frames[1][1]["memory"])
            )
        if n == t:
            assert (r[2], s[2]) == (0, 2)
        damage.append(rank(paths[main]["bad"][n][1]) != rank(paths[main]["ref"][n][1]))
        items.append(record(frames, routes, damage[-1], n))
    ans = report(seed, k, kind, interrupt, items, routes, damage)
    assert ans["scores"]["memory"] == separate[main]["scores"]["memory"]

    def totals(sl):
        return a.summary(sl, tuple(routes))["scores"]

    ans["window"] = {
        "t": t,
        "base": base,
        "choice": locked,
        "same": det["same"],
        "mask": int(det["x"][2]),
        "error": det["err"],
        "margin": [gap(det[z_]) for z_ in ("values", "wrong")],
        "wrong": rank(det["wrong"]),
        "now": totals(items[t : t + 1]),
        "follow": totals(items[t + 1 : t + 4]),
        "late": totals(items[t + 4 :]) if t < 20 else None,
    }
    return ans


def batch(seed, idx, weights, model):
    params = j.h.fit(seed)
    return [
        compare(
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
