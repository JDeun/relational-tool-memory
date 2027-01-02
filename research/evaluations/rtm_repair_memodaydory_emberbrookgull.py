"""Cross-fit common trust for the next action while keeping the final read aligned."""

import json
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_brighthavenwren import agent, coeff, core, design, ledger

SEEDS = range(229301001, 229301005)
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


def crossfit(R, F, M, obs, old, X):
    from rtm_repair_memodaydory_brighthavenwren import gate, u

    x, row, y = obs
    d = u.p.context(R)[1]
    assert len(y) == 384
    loss = np.full(len(y), np.nan)
    for j in (0, 1):
        test = np.arange(len(y)) % 2 == j
        train = tuple(a[~test] for a in obs)
        _, choice = gate.decode(R, F, M, train, old, False, "four")
        w, _, _ = agent.posterior(gate.Features(R, M, train, False), old, False)
        r = row[test]
        p = agent.select(x[test], M[r], w)[0] * d[r]
        q = gate.apply(x[test], M[r], choice) * d[r]
        loss[test] = (y[test] - q) ** 2 - (y[test] - p) ** 2
    assert np.isfinite(loss).all()
    out = X.copy()
    out[:, 7] = np.bincount(row, weights=loss, minlength=len(d)) / (
        4.0 + np.bincount(row, minlength=len(d))
    )
    return out


def eligible(v, req):
    safe = (v.u < 0.5 - 1e-10).reshape(-1, 2).all(1)
    return req & ~np.repeat(safe, 2)


def allocate(plans, value, local_only=False):
    f, a = plans
    different = f != a
    both = (f >= 0) & (a >= 0)
    better = (f >= 0) & ((a < 0) | (value[0] > value[1]))
    local = np.where(both & better, f, a)
    if local_only:
        return local, local
    own = np.where(better, f, a)
    k = int(np.sum(different & (a >= 0)))
    pool = np.flatnonzero(different)
    score = np.max(value, axis=0)
    ranking = np.lexsort((pool, a[pool] < 0, -score[pool]))
    use = pool[ranking[:k]]
    chosen = a.copy()
    chosen[pool] = -1
    chosen[use] = own[use]
    assert np.sum(chosen >= 0) == np.sum(a >= 0) == np.sum(local >= 0)
    assert np.all(chosen[~different] == a[~different])
    return chosen, local


def common_signal(signals, X):
    f, a = signals
    w = np.clip(0.5 + 2 * X[:, 7], 0, 1)
    return f + (a - f) * w


def plan(
    v,
    op,
    wt,
    L,
    H,
    refs,
    signals,
    req,
    choices,
    X,
    expanded=False,
    local_only=False,
    clock=None,
):
    from time import perf_counter_ns as now

    from rtm_repair_memodaydory_palesprucetern import slice_options, subset

    if clock is not None:
        mark = now()
    from rtm_repair_memodaydory_cedarisleauk import forecast
    from rtm_repair_memodaydory_hillbanksnipe import p
    from rtm_repair_memodaydory_palesprucetern import fused, reference

    plans = np.full((2, len(req) // 2), -1)
    originals = []
    allow = req if expanded else eligible(v, req)
    for j in (1, 0):
        signal = signals[j]
        S = p.route(L, H, signal)
        parent, ix, a, _ = (reference if expanded else fused)(
            v, op, wt, S, refs, allow, choices
        )
        originals.insert(0, parent)
        plans[j, ix // 2] = 2 * a + ix % 2
    if clock is not None:
        mark2 = now()
    value = np.full(plans.shape, -np.inf)
    relevant = plans[0] != plans[1]
    ix = np.flatnonzero(np.repeat(relevant, 2)) if not expanded else np.arange(len(req))
    if len(ix):
        vs = subset(v, ix)
        likelihood = forecast(
            vs, op, wt[:, ix], p.route(L, H, common_signal(signals, X)), refs
        )
        prior = likelihood(vs.u)
        twin = prior[np.arange(len(ix)) ^ 1]
        gains = np.stack(
            [
                (prob * likelihood(yes) + (1 - prob) * likelihood(no) - prior) * twin
                - 0.001
                for prob, no, yes in slice_options(choices, ix)
            ]
        )
        for j, codes in enumerate(plans):
            i = np.flatnonzero((codes >= 0) & relevant)
            value[j, i] = np.round(
                gains[codes[i] // 2, np.searchsorted(ix, 2 * i + codes[i] % 2)], 10
            )
    if clock is not None:
        mark3 = now()
    chosen, local = allocate(plans, value, local_only)
    if clock is not None:
        clock.extend(
            [
                mark2 - mark,
                mark3 - mark2,
                now() - mark3,
                int((req & ~allow).sum() // 2),
                len(ix) // 2,
            ]
        )
    if expanded:
        can = []
        for i, (a, b) in enumerate(plans.T):
            if a == b:
                continue
            high = max(
                (value[j, i], j, row) for j, row in enumerate((a, b)) if row >= 0
            )
            can.append((-high[0], b < 0, i, high[2]))
        n = sum(not t[1] for t in can)
        ref = plans[1].copy()
        for rank, (_, _, i, r) in enumerate(sorted(can)):
            ref[i] = r if rank < n else -1
        np.testing.assert_array_equal(chosen, ref)
    return chosen, local, plans, np.stack(originals)


def convert(code, base):
    sel = np.repeat((code < 0) | (code == base), 2)
    actions = np.full(len(sel), -1)
    q = np.flatnonzero(code >= 0)
    actions[q * 2 + code[q] % 2] = code[q] // 2
    return sel, actions


def early(box, x, kind, req, v, op, wt, views, policy, call):
    from rtm_repair_memodaydory_hillbanksnipe import g, model, p
    from rtm_repair_memodaydory_palesprucetern import subset

    choices = policy(x, kind, v.u)
    L, H, _, refs = views[0][0]
    signals = (box["f"], box["a"])
    params = (v, op, wt, L, H, refs, signals, req, choices, box["cross"])
    chosen, local, plans, parents = plan(*params)
    other = plan(*params, expanded=True)
    for r0, r1 in zip((chosen, local, plans), other[:3], strict=True):
        np.testing.assert_array_equal(r0, r1)
    np.testing.assert_array_equal(parents[:, req], other[3][:, req])
    select, actions = convert(chosen, plans[1])
    fixed, original = convert(plans[1], plans[1])
    inverse = box["cross"].copy()
    inverse[:, 7] *= -1
    variants = []
    for signal in (inverse, box["X"]):
        alt = plan(*params[:-1], signal)[0]
        variants.append(convert(alt, plans[1])[1])
    assert np.array_equal(fixed, box["initial_pick"])
    box["late"] = select

    def observe(mask):
        ix = np.flatnonzero(mask >= 0)
        answer = call(x, ix, mask[ix])
        data = np.zeros(len(req), bool)
        data[ix] = answer
        return data

    def update(mask, replies):
        ids = np.flatnonzero(mask >= 0)
        yes, no = [
            np.stack([arm[j] for arm in choices])[mask[ids], ids] for j in (2, 1)
        ]
        val = v.u.copy()
        val[ids] = np.where(replies[ids], yes, no)
        return v._replace(u=val)

    ids = np.flatnonzero(actions >= 0)
    assert np.all(np.where(select, parents[1], parents[0])[ids] != g.public(v)[ids])
    reply = observe(actions)
    replies = [observe(m0) for m0 in variants]
    idx, t, r = box["tapes"][1]
    expect = np.full(len(req), -1)
    expect[idx] = t
    np.testing.assert_array_equal(original, expect)
    old_reply = np.zeros(len(req), bool)
    old_reply[idx] = r
    for alt, z in [(original, old_reply), *zip(variants, replies, strict=True)]:
        shared = (actions >= 0) & (actions == alt)
        np.testing.assert_array_equal(reply[shared], z[shared])

    def read(sel, after, expanded=False):
        out = g.public(v).copy()
        for flag, signal in enumerate(signals):
            selected = req & (sel == flag)
            if not selected.any():
                continue
            ix = np.flatnonzero(req if expanded else selected)
            vs = subset(after, ix)
            tabs = []
            for j in (0, 3):
                l0, h0, _, rr = views[j][0]
                tabs.append((p.route(l0, h0, signal), rr))
            before = parents[flag, ix]
            later, _ = model.e.constrained(vs, op, *tabs[0], wt[:, ix], False)
            _, lock = model.e.constrained(vs, op, *tabs[1], wt[:, ix], False)
            pub = g.public(vs)
            ans = model.e.conditional(
                vs,
                model.e.factors(vs, op, wt[:, ix]),
                tabs[1][0],
                lock | (before == pub) | (later == pub),
            )
            out[ix[selected[ix]]] = ans[selected[ix]]
        return out

    changed = update(actions, reply)
    out = read(fixed, changed)
    np.testing.assert_array_equal(out, read(fixed, changed, True))
    output = read(select, update(original, old_reply))
    box["replyout"] = output
    box["prepair"] = out
    box["ranked"] = read(select, changed)
    box["negative"], box["insample"] = [
        read(fixed, update(m0, r0)) for m0, r0 in zip(variants, replies, strict=True)
    ]
    box["actual"] = (actions, reply, out)
    box["old_check"] = read(fixed, update(original, old_reply))
    both = (plans >= 0).all(0)
    diff = plans[0] != plans[1]
    switched = chosen != plans[1]
    unequal = (out != box["old_check"]).reshape(-1, 2).any(1)
    assert not np.any(unequal & ~switched) and not np.any(switched & ~diff)
    added = (chosen >= 0) & (plans[1] < 0)
    removed = (chosen < 0) & (plans[1] >= 0)
    assert added.sum() == removed.sum()
    box["opportunity"] = [
        int(t0.sum())
        for t0 in (
            both,
            (plans >= 0).any(0),
            diff,
            both & (plans[0] % 2 != plans[1] % 2),
        )
    ]
    box["effect"] = [int(t0.sum()) for t0 in (diff, switched, ~select[::2], unequal)]
    box["shift"] = [
        int(t0.sum())
        for t0 in (
            added,
            removed,
            (chosen != local),
            local != plans[1],
            (out != box["ranked"]).reshape(-1, 2).any(1),
        )
    ]
    box["different"] = int((original != actions).sum())
    box["cost"] = [
        int(req.sum() // 2),
        int((select & req).sum() // 2),
        len(ids),
        int((actions == 0).sum()),
        int(reply.sum()),
        int(req.sum()),
        int(np.unique(select[req]).size),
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
        select = box["late"] = np.ones(len(req), bool)
        possible = req & m.t.active(u, probe.size) & ~now
        L, H = box["edges"]
        parts = (v, op, L, H, (box["f"], box["a"]), select, u)
        paths, ok = dispatch(*parts)
        full, cert = dispatch(*parts, expanded=True)
        np.testing.assert_allclose(full, paths, atol=2e-12, rtol=0)
        np.testing.assert_array_equal(ok, cert)
        if profile is not None:
            profile(parts) if callable(profile) else None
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
        assert box["planned"][5:7] == [0, 0]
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
                cross=crossfit(R, F, M, obs, old, X),
                X=X,
                f=f,
                a=a,
                p=coarse,
                b=constant,
                take=take,
                latepick=late,
                score=score,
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
        pred["pairout"] = np.where(req, box["ranked"], pred["fourfree"])
        np.testing.assert_array_equal(box["old_check"][req], pred["alignfree"][req])
        pred["replyout"] = np.where(req, box["replyout"], pred["fourfree"])
        if isinstance(profile, list):
            profile.extend(box["actual"])
        pred["half"] = np.where(req, box["negative"], pred["fourfree"])
        pred["endpair"] = np.where(req, box["insample"], pred["fourfree"])
        pred["prepair"] = np.where(req, box["prepair"], pred["fourfree"])
        kw["info"]["discrepancy"] = [
            box["different"],
            int((pred["prepair"] != pred["alignfree"]).sum()),
        ]
        np.testing.assert_array_equal(mix, pred["directfit"])

        def pairs(q):
            return q.reshape(-1, 2).any(1)

        def count(q):
            return int(q.sum())

        info = kw["info"]
        info["opportunity"] = box["opportunity"]
        info["shift"] = box["shift"]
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
            "half",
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
