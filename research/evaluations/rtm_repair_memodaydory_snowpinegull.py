"""Choose a type intervention using competing predictions after a single shared delay."""

import json
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_brighthavenwren import agent, coeff, core, design, ledger

SEEDS = range(227301001, 227301005)
EXTRA = (
    "aligned",
    "latepick",
    "bothfirst",
    "latefirst",
    "pairout",
    "half",
    "endpair",
    "prepair",
    "replyout",
)


def pair_features(X, labels):
    rows = X.reshape(2, -1, X.shape[1])
    return rows[:, labels].mean((0, 2)).reshape(-1, 2, X.shape[1]).mean(1)


def targets(f, a, matched, y):
    def pair(z):
        return (z == y).reshape(-1, 2).all(1).astype(int)

    def single(z):
        return (z == y).reshape(-1, 2).mean(1)

    return np.column_stack(
        [pair(a) - pair(f), single(a) - single(f), pair(a) - pair(matched)]
    )


def develop(s, k, t, r, n):
    box = {}
    original = core.gate.observe

    def extend(state, alt, info):
        R, F, M, obs, old = [state[key] for key in ("R1", "F1", "M1", "obs", "old")]
        f, a, _, _, X = design(R, F, M, obs, old)
        np.testing.assert_allclose(a, state["z"], atol=2e-12, rtol=0.0)
        np.testing.assert_allclose(f, alt["four"], atol=2e-12, rtol=0.0)
        box["X"] = X

    def watch(x, kind, req, v, op, wt, views, *args, **kwargs):
        if "X" in box:
            box["Z"] = pair_features(box["X"], v.labels)
        return original(x, kind, req, v, op, wt, views, *args, **kwargs)

    def after(target, groups, pred, kw, record, state):
        req = record["req"]
        np.testing.assert_array_equal(req[::2], req[1::2])
        y = targets(pred["fourfree"], pred["protected"], pred["four"], target)
        box["rows"] = (box["Z"][req[::2]], y[req[::2]])

    with patch.object(core.gate, "observe", watch):
        agent.compare(s, k, t, r, n, controls=("fourfree",), extend=extend, after=after)
    return box["rows"]


def fitmix(X, Y):
    joint, single = [coeff(X, col) for col in Y.T[:2]]
    target = Y[:, :2].mean(1)
    common = coeff(X, target)
    np.testing.assert_allclose(common, (joint + single) / 2, rtol=0, atol=2e-12)
    return [common, single, joint, np.r_[target.mean(), np.zeros(X.shape[1] - 1)]]


def train(seed, t=None, r=None):
    if t is None:
        t = core.a.c.fit(seed + 50)
    if r is None:
        r = core.sensor.learn(seed)
    X, Y = [
        np.concatenate(v)
        for v in zip(
            *[develop(seed + 40 + 100 * k, k, t, r, 256) for k in range(8)], strict=True
        )
    ]
    assert len(X) > 0
    p = fitmix(X, Y)
    return p, [
        len(Y),
        *[(Y[:, j] > 0).sum().item() for j in range(3)],
        *[(Y[:, j] < 0).sum().item() for j in range(3)],
        int(np.sum(Y[:, :2].any(1))),
        int(np.sum(Y[:, 0] != 0)),
    ]


def arbitrate(initial, acts, value):
    both = (acts[0] >= 0) & (acts[1] >= 0)
    disagree = both & (acts[0] != acts[1])
    gap = np.round(value[1] - value[0], 10)
    return np.where(disagree & (gap != 0), gap > 0, initial), disagree


def pick(v, op, wt, L, H, refs, signals, req, choices, initial, expanded=False):
    from rtm_repair_memodaydory_hillbanksnipe import p
    from rtm_repair_memodaydory_palesprucetern import fused, reference

    proposals = np.full((2, len(req) // 2), -1)
    value = np.zeros_like(proposals, float)
    for j, signal in enumerate(signals):
        S = p.route(L, H, signal)
        _, ix, a, profit = (reference if expanded else fused)(
            v, op, wt, S, refs, req, choices
        )
        proposals[j, ix // 2] = 2 * a + ix % 2
        value[j, ix // 2] = profit
    chosen, disagree = arbitrate(initial[::2], proposals, value)
    return np.repeat(chosen, 2), disagree, proposals


def early(box, x, kind, req, v, op, wt, views, policy, call):
    from rtm_repair_memodaydory_hillbanksnipe import g, model, p
    from rtm_repair_memodaydory_palesprucetern import fused, slice_options, subset

    choices = policy(x, kind, v.u)
    L, H, _, refs = views[0][0]
    params = (
        v,
        op,
        wt,
        L,
        H,
        refs,
        (box["f"], box["a"]),
        req,
        choices,
        box["initial_pick"],
    )
    select, disagree, plans = pick(*params)
    for q0, q1 in zip(
        (select, disagree, plans), pick(*params, expanded=True), strict=True
    ):
        np.testing.assert_array_equal(q0, q1)
    box["late"] = select
    box["success"] = disagree
    assert np.array_equal(select[::2], select[1::2])
    box["opportunity"] = [
        int(t.sum())
        for t in (
            (plans >= 0).all(0),
            (plans >= 0).any(0),
            ((plans[0] != plans[1]) & (plans >= 0).any(0)),
            disagree & (plans[0] % 2 != plans[1] % 2),
        )
    ]
    actions = np.full(len(req), -1)
    initial = g.public(v).copy()
    parts = []
    for flag, signal in enumerate((box["f"], box["a"])):
        ix = np.flatnonzero((select == flag) & req)
        if not len(ix):
            continue
        vs = subset(v, ix)
        tables = []
        for j in (0, 3):
            L, H, _, refs = views[j][0]
            tables.append((p.route(L, H, signal), refs))
        local, ids, acts, _profit = fused(
            vs,
            op,
            wt[:, ix],
            *tables[0],
            np.ones(len(ix), bool),
            slice_options(choices, ix),
        )
        actions[ix[ids]] = acts
        initial[ix] = local
        parts.append((ix, vs, tables))
    ids = np.flatnonzero(actions >= 0)
    assert len(ids) == len(np.unique(ids // 2)) and np.all(
        initial[ids] != g.public(v)[ids]
    )
    act = actions[ids]
    reply = call(x, ids, act)
    yes, no = [np.stack([arm[j] for arm in choices])[act, ids] for j in (2, 1)]
    changed = v.u.copy()
    changed[ids] = np.where(reply, yes, no)
    out = g.public(v).copy()
    for ix, vs, tables in parts:
        now = vs._replace(u=changed[ix])
        base, _ = model.e.constrained(vs, op, *tables[0], wt[:, ix], False)
        fixed, _ = model.e.constrained(now, op, *tables[0], wt[:, ix], False)
        _, lock = model.e.constrained(now, op, *tables[1], wt[:, ix], False)
        pub = g.public(now)
        out[ix] = model.e.conditional(
            now,
            model.e.factors(now, op, wt[:, ix]),
            tables[1][0],
            lock | (base == pub) | (fixed == pub),
        )
    # Compare with the selected entries in two independently executed controls.
    expect = np.full(len(req), -1)
    replies = np.zeros(len(req), bool)
    assert len(box["tapes"]) == 5
    for flag, (idx, t, r) in enumerate(box["tapes"][:2]):
        use = box["initial_pick"][idx] == flag
        expect[idx[use]] = t[use]
        replies[idx[use]] = r[use]
    from rtm_repair_memodaydory_palesprucetern import reference

    check = np.full(len(req), -1)
    selected = g.public(v).copy()
    output = g.public(v).copy()
    expected_u = v.u.copy()
    chosen = np.flatnonzero(expect >= 0)
    saved = [
        np.stack([arm[j] for arm in choices])[expect[chosen], chosen] for j in (2, 1)
    ]
    expected_u[chosen] = np.where(replies[chosen], *saved)
    for flag, signal in enumerate((box["f"], box["a"])):
        use = (select == flag) & req
        tables = []
        for j in (0, 3):
            L, H, _, refs = views[j][0]
            tables.append((p.route(L, H, signal), refs))
        _, ix, acts, _ = reference(v, op, wt, *tables[0], req, choices)
        check[ix[use[ix]]] = acts[use[ix]]
        adjusted = v._replace(u=changed)
        base, _ = model.e.constrained(v, op, *tables[0], wt, False)
        fixed, _ = model.e.constrained(adjusted, op, *tables[0], wt, False)
        _, lock = model.e.constrained(adjusted, op, *tables[1], wt, False)
        pub = g.public(adjusted)
        candidate = model.e.conditional(
            adjusted,
            model.e.factors(adjusted, op, wt),
            tables[1][0],
            lock | (base == pub) | (fixed == pub),
        )
        selected[use] = candidate[use]
        baseline = v._replace(u=expected_u)
        recovered, _ = model.e.constrained(baseline, op, *tables[0], wt, False)
        _, unchanged = model.e.constrained(baseline, op, *tables[1], wt, False)
        delayed = model.e.conditional(
            baseline,
            model.e.factors(baseline, op, wt),
            tables[1][0],
            unchanged | (base == pub) | (recovered == pub),
        )
        output[use] = delayed[use]
    np.testing.assert_array_equal(check, actions)
    np.testing.assert_array_equal(selected[req], out[req])
    shared = ids[expect[ids] == act]
    np.testing.assert_array_equal(replies[shared], reply[expect[ids] == act])
    box["replyout"] = output
    changed_pairs = (expect != actions).reshape(-1, 2).any(1)
    unequal = (out != output).reshape(-1, 2).any(1)
    changed_choice = (select != box["initial_pick"])[::2] & req[::2]
    assert not np.any(unequal & ~changed_pairs) and not np.any(
        changed_pairs & ~changed_choice
    )
    assert np.array_equal(changed_choice, changed_pairs)
    assert len(chosen) == len(ids)
    box["effect"] = [
        int(t.sum()) for t in (box["success"], changed_choice, changed_pairs, unequal)
    ]
    box["different"] = int((expect != actions).sum())
    box["prepair"] = out
    box["cost"] = [
        int(req.sum() // 2),
        int((select & req).sum() // 2),
        len(ids),
        int((act == 0).sum()),
        int(reply.sum()),
        sum(len(z[0]) for z in parts),
        len(parts),
    ]


def dispatch(v, op, L, H, signals, select, u, expanded=False):
    from rtm_repair_memodaydory_hillbanksnipe import m, p
    from rtm_repair_memodaydory_palesprucetern import subset

    assert len(select) == len(u) and np.array_equal(select[::2], select[1::2])
    if expanded:
        a, b = [p.route(L, H, q) for q in signals]
        return (
            np.where(
                select[None, :, None], m.h.project(v, op, b), m.h.project(v, op, a)
            ),
            ~np.where(select, m.f.certificate(u, b), m.f.certificate(u, a)),
        )
    paths = np.empty((2, len(select), L.shape[-1]))
    ok = np.zeros(len(select), bool)
    for flag, signal in enumerate(signals):
        ix = np.flatnonzero(select == flag)
        if not len(ix):
            continue
        S = p.route(L, H, signal)
        paths[:, ix] = m.h.project(subset(v, ix), op, S)
        ok[ix] = ~m.f.certificate(u[ix], S)

    return paths, ok


def trial(seed, k, t, r, par, n=256, profile=None):
    par, diagnostics = par
    box = {"tapes": [], "delays": []}
    original = core.gate.observe

    from rtm_repair_memodaydory_hillbanksnipe import m, p

    ask0, decide0, finish0, route0 = m.ask, m.initial_policy.decide, m.s.finish, p.route

    def decide(st, safe, fee, fail, est):
        answered = decide0(st, safe, fee, fail, est)
        box["initial"] = (st[1], answered)
        return answered

    def finish(*args, **kwargs):
        out = finish0(*args, **kwargs)
        if "score" not in box:
            box["prior"] = out[:2]
        return out

    def route(L, H, z, *args, **kwargs):
        out = route0(L, H, z, *args, **kwargs)
        if (
            "score" in box
            and "edges" not in box
            and np.array_equal(z, np.where(box["take"], box["a"], box["f"]))
        ):
            box["edges"] = L, H
        return out

    def ask(z, probe, allowed, fee, fail, stats, rule, sign):
        if rule != "pair":
            return ask0(z, probe, allowed, fee, fail, stats, rule, sign)
        if "score" not in box:
            out = ask0(z, probe, allowed, fee, fail, stats, rule, sign)
            box["delays"].append(out[:2])
            return out
        assert len(box["delays"]) == 5
        ctx, v = box["prior"]
        u, now = box["initial"]
        w = ctx[0]
        req = m.chance(z, n)
        op = t[1][2]
        est = m.cal.select(m.cal.portfolio(z, k), t)["memory"]
        rows = box["score"].reshape(2, -1)
        scores = rows[:, v.labels].mean((0, 2))
        select = box["late"] = np.repeat(
            np.round(scores.reshape(-1, 2).mean(1), 10) > 0, 2
        )
        possible = req & m.t.active(u, probe.size) & ~now
        L, H = box["edges"]
        parts = (v, op, L, H, (box["f"], box["a"]), select, u)
        paths, ok = dispatch(*parts)
        full, cert = dispatch(*parts, expanded=True)
        np.testing.assert_allclose(full, paths, atol=2e-12, rtol=0)
        np.testing.assert_array_equal(ok, cert)
        if profile is not None:
            profile(parts)
        stat = m.probability(w, est, paths, fail)
        loc, reply, second = ask0(z, probe, possible & ok, fee, fail, stat, rule, sign)
        take = loc < 3
        assert not (take & (ctx[1] < 3)).any()
        coef = m.base.merge(t[0], est, take)
        box["weight"] = m.weights(
            w, coef, np.minimum(ctx[1], loc), np.where(take, reply, ctx[2])
        )
        box["initial_pick"] = select

        expect, answer = [
            np.where(select, right, left)
            for left, right in zip(*box["delays"][:2], strict=True)
        ]
        outcome = ask0(z, probe, allowed, fee, fail, stats, rule, sign)
        changed = outcome[0] != loc
        box["planned"] = [
            int(v0)
            for v0 in (
                take.sum(),
                second,
                (take & (reply == 0)).sum(),
                round(fee[take].sum() * 10000),
                changed.sum(),
                (expect != loc).sum(),
                (take & (answer != reply)).sum(),
                ((outcome[0] < 3) & ~take).sum(),
                (take & (outcome[0] == 3)).sum(),
            )
        ]
        return outcome

    def interpret(key, state, R, F, M, obs, dense=False):
        old = state["old"]
        if key in ("static", "alignfree"):
            return agent.transfer(R, F, M, obs, old, dense, stay=key == "static")
        f, a, choice, wt, X = design(R, F, M, obs, old, dense)
        score = X @ par[0]
        take = np.round(score, 10) > 0
        late, coarse, constant = [np.round(X @ b, 10) > 0 for b in par[1:4]]
        if key == "latefree":
            return np.where(late, a, f), choice, wt
        if key == "bothfree":
            return np.where(coarse, a, f), choice, wt
        if key == "crossfree":
            return np.where(constant, a, f), choice, wt
        assert key == "active"
        if not dense:
            box.update(
                f=f, a=a, p=coarse, b=constant, take=take, latepick=late, score=score
            )
        else:
            np.testing.assert_array_equal(take, box["take"])
            np.testing.assert_array_equal(late, box["latepick"])
            np.testing.assert_allclose(score, box["score"], rtol=0.0, atol=2.0e-12)
        return np.where(take, a, f), choice, wt

    def extend(state, alt, info):
        f, a, choose, late, p, b = [
            box[q] for q in ("f", "a", "take", "latepick", "p", "b")
        ]
        alt.update(
            aligned=a,
            latepick=np.where(late, a, f),
            bothfirst=np.where(p, a, f),
            latefirst=np.where(b, a, f),
            half=0.5 * (a + f),
        )
        info["training"] = diagnostics[:7]
        info["support"] = diagnostics[7:]
        info["learned"] = [
            len(f),
            int(choose.sum()),
            int(late.sum()),
            int(np.sum(choose != late)),
            int(np.sum(abs(a - f) > 1e-10)),
            int(np.sum(abs(state["z"] - f) > 1e-10)),
        ]

    def watch(x, kind, req, v, op, wt, views, *args, **kwargs):
        if "score" in box:
            box["public"] = core.gate.g.public(v)
            np.testing.assert_array_equal(v.labels, box["prior"][1].labels)
            np.testing.assert_array_equal(req, m.chance(seed, n))
            early(box, x, kind, req, v, op, box["weight"], views, *args, **kwargs)
        result = original(x, kind, req, v, op, wt, views, *args, **kwargs)
        box["tapes"].append(result[3:6])
        return result

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(EXTRA)
        req = record["req"]
        f, a, mix = pred["four"], pred["aligned"], pred["protected"]
        late = np.where(box["late"], a, f)
        pred["pairout"] = late
        pred["replyout"] = np.where(req, box["replyout"], pred["fourfree"])
        pred["endpair"] = np.where(
            box["initial_pick"], pred["alignfree"], pred["fourfree"]
        )
        pred["prepair"] = np.where(req, box["prepair"], pred["fourfree"])
        kw["info"]["discrepancy"] = [
            box["different"],
            int((pred["prepair"] != pred["endpair"]).sum()),
        ]
        np.testing.assert_array_equal(mix, pred["directfit"])

        def pairs(q):
            return q.reshape(-1, 2).any(1)

        def count(q):
            return int(q.sum())

        info = kw["info"]
        info["opportunity"] = box["opportunity"]
        info["effect"] = box["effect"]
        info["planned"] = box["planned"]
        info["precheck"] = box["cost"]
        info["offer"] = [
            count(pairs((a != f) & req)),
            count(box["late"] & req) // 2,
            count(pairs((mix != f) & req)),
            count(pairs((mix != a) & req)),
            count(pairs((mix != late) & req)),
            count((mix != a) & (mix != f) & req),
            count(pairs((mix != pred["latepick"]) & req)),
            count(req) // 2,
        ]
        info["transitions"] = ledger.changes(target, groups, pred, box["public"])
        stats = []
        valid = req & record["held"] & groups.astype(bool)
        for key in (
            "fourfree",
            "alignfree",
            "latefree",
            "bothfree",
            "crossfree",
            "pairout",
            "latepick",
            "endpair",
            "prepair",
            "directfit",
        ):
            good = mix == target
            baseline = pred[key] == target
            m, n0 = [q.reshape(-1, 2).all(1) for q in (good, baseline)]
            stats.extend([count(m & ~n0), count(~m & n0)])
            for mask in (~groups.astype(bool), groups.astype(bool), valid):
                stats.extend(
                    [count(good & ~baseline & mask), count(~good & baseline & mask)]
                )
        info["contrast"] = stats
        compare = []
        for key in (
            "fourfree",
            "alignfree",
            "latefree",
            "bothfree",
            "crossfree",
            "pairout",
            "protected",
            "endpair",
            "replyout",
        ):
            pair = pred["prepair"] == target
            other = pred[key] == target
            both, either = [q0.reshape(-1, 2).all(1) for q0 in (pair, other)]
            compare.extend([count(both & ~either), count(either & ~both)])
            for part0 in (~groups.astype(bool), groups.astype(bool), valid):
                compare.extend(
                    [count(pair & ~other & part0), count(~pair & other & part0)]
                )
        info["precompare"] = compare

    with (
        patch.object(core.gate, "observe", watch),
        patch.object(m, "ask", ask),
        patch.object(m.s, "finish", finish),
        patch.object(m.initial_policy, "decide", decide),
        patch.object(p, "route", route),
    ):
        return agent.compare(
            seed,
            k,
            t,
            r,
            n,
            controls=("fourfree", "alignfree", "latefree", "bothfree", "crossfree"),
            interpret=interpret,
            extend=extend,
            after=after,
        )


def run(seed):
    t = core.a.c.fit(seed + 50)
    r = core.sensor.learn(seed)
    par = train(seed, t, r)
    return [
        list(core.gate.d.WIDTH),
        [trial(seed + 100 * k, k, t, r, par) for k in range(8)],
    ]


def study(seeds):
    return [run(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
