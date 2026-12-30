"""Compete with historical structure using a prior independent of the responses."""

import json
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_brighthavenwren import agent, coeff, core, design, ledger

SEEDS = range(231301001, 231301005)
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


def independent(seed, child=49):
    from rtm_repair_memodaydory_granitepondtern import fresh

    pairs = fresh(seed, child).permutation(42)[:12].reshape(6, 2)
    base = np.tile(pairs, (8, 1))
    return np.column_stack((base, base + 42 * np.repeat(np.arange(1, 9), 6)[:, None]))


def mixed(seed, old, R, F, M, obs, dense=False, control=False):
    from time import perf_counter_ns

    h = agent.gate.Features(R, M, obs, dense)
    ids, p = agent.hypotheses(old)
    beta, bf = agent.solve(h, ids, dense)
    hist, wh, _ = agent.combine(h, ids, p, beta, bf)
    original = agent.select(F, M, hist)[0]
    start = perf_counter_ns()
    alt = independent(seed)
    beta2, bf2 = agent.solve(h, alt, dense)
    uniform = np.full(len(alt), 0.8 / len(alt))
    coef, w, _ = agent.combine(
        h,
        np.vstack([ids, alt]),
        np.r_[p * 0.5, uniform * 0.5],
        np.vstack([beta, beta2]),
        np.r_[bf, bf2],
    )
    signal = agent.select(F, M, coef)[0]
    cost = perf_counter_ns() - start
    comparison = None
    if control:
        np.testing.assert_allclose(
            [p.sum(), uniform.sum(), w.sum()], [0.8, 0.8, 1.0], rtol=0, atol=1e-12
        )
        free, wi, _ = agent.combine(h, alt, uniform, beta2, bf2)
        z = wi[48] / (wi[48] + wh[48])
        direct = z * hist + (1 - z) * free
        np.testing.assert_allclose(direct, coef, rtol=0, atol=2e-12)
        np.testing.assert_allclose(
            agent.select(F, M, direct)[0], signal, rtol=0, atol=2e-12
        )
        extra = independent(seed, 50)
        b3, f3 = agent.solve(h, extra, dense)
        wide = agent.combine(
            h,
            np.vstack([alt, extra]),
            np.full(96, 0.8 / 96),
            np.vstack([beta2, b3]),
            np.r_[bf2, f3],
        )[0]
        comparison = (agent.select(F, M, free)[0], agent.select(F, M, wide)[0])
    return signal, original, cost, w[48:96].sum(), comparison


def eligible(v, req):
    safe = (v.u < 0.5 - 1e-10).reshape(-1, 2).all(1)
    return req & ~np.repeat(safe, 2)


def early(box, x, kind, req, v, op, wt, views, policy, call):
    from rtm_repair_memodaydory_hillbanksnipe import g, model, p
    from rtm_repair_memodaydory_palesprucetern import fused, reference, subset

    choices = policy(x, kind, v.u)
    L, H, _, refs = views[0][0]
    signals = (box["res"], box["a"])
    codes = []
    for signal in signals:
        S = p.route(L, H, signal)
        parent, ids, kind0, _ = fused(v, op, wt, S, refs, eligible(v, req), choices)
        ref = reference(v, op, wt, S, refs, req, choices)
        for a, b in zip(
            (parent[req], ids, kind0), (ref[0][req], *ref[1:3]), strict=True
        ):
            np.testing.assert_array_equal(a, b)
        code = np.full(len(req) // 2, -1)
        code[ids // 2] = 2 * kind0 + ids % 2
        codes.append(code)
    alt, orig = codes
    both = (orig >= 0) & (alt >= 0)
    chosen = np.where(both, alt, orig)

    def actions(z):
        a0 = np.full(len(req), -1)
        ii = np.flatnonzero(z >= 0)
        a0[2 * ii + z[ii] % 2] = z[ii] // 2
        return a0

    orig_act = actions(orig)
    changed = actions(chosen)
    ix = np.flatnonzero(changed >= 0)
    reply = np.zeros(len(req), bool)
    reply[ix] = call(x, ix, changed[ix])
    idx, t, r = box["tapes"][1]
    np.testing.assert_array_equal(np.flatnonzero(orig_act >= 0), idx)
    np.testing.assert_array_equal(orig_act[idx], t)
    old_reply = np.zeros(len(req), bool)
    old_reply[idx] = r
    same = (changed == orig_act) & (changed >= 0)
    np.testing.assert_array_equal(old_reply[same], reply[same])
    assert len(idx) == len(ix)

    def update(mask, replies):
        ids = np.flatnonzero(mask >= 0)
        yes, no = [
            np.stack([arm[j] for arm in choices])[mask[ids], ids] for j in (2, 1)
        ]
        val = v.u.copy()
        val[ids] = np.where(replies[ids], yes, no)
        return v._replace(u=val)

    def read(signal, after):
        out = g.public(v).copy()
        ix = np.flatnonzero(req)
        if not len(ix):
            return out
        vs = subset(after, ix)
        tabs = []
        for j in (0, 3):
            l0, h0, _, rr = views[j][0]
            tabs.append((p.route(l0, h0, signal), rr))
        before = parent[ix]
        later, _ = model.e.constrained(vs, op, *tabs[0], wt[:, ix], False)
        _, lock = model.e.constrained(vs, op, *tabs[1], wt[:, ix], False)
        pub = g.public(vs)
        out[ix] = model.e.conditional(
            vs,
            model.e.factors(vs, op, wt[:, ix]),
            tabs[1][0],
            lock | (before == pub) | (later == pub),
        )
        return out

    base = update(orig_act, old_reply)
    other = update(changed, reply)
    out = read(signals[0], base)
    np.testing.assert_array_equal(out, read(box["dense"], base))
    box["prepair"] = out
    box["old_check"] = read(signals[1], base)
    box["ranked"] = read(signals[0], other)
    box["replyout"] = read(signals[1], other)
    box["negative"] = read(-signals[0], base)
    box["insample"] = read(box["independent"][0], base)
    box["wide"] = read(box["independent"][1], base)
    box["zero"] = read(np.zeros_like(signals[0]), base)
    box["attenuate"] = read(box["reduced"], base)
    box["actual"] = (orig_act, old_reply, out)
    diff = orig != alt
    switched = chosen != orig
    affected = np.any((out != box["old_check"]).reshape(-1, 2), 1)
    unequal = np.any((out != box["ranked"]).reshape(-1, 2), 1)
    assert not np.any(unequal & ~switched)
    assert not np.any(
        np.any((box["old_check"] != box["replyout"]).reshape(-1, 2), 1) & ~switched
    )
    box["late"] = ~np.repeat(switched, 2)
    different = abs(signals[0] - signals[1]) > 1e-10
    box["opportunity"] = [
        int(t0.sum())
        for t0 in (both, (orig >= 0) | (alt >= 0), diff, both & (orig % 2 != alt % 2))
    ]
    box["effect"] = [int(t0.sum()) for t0 in (diff, switched, unequal, affected)]
    box["shift"] = [
        len(different),
        int(different.sum()),
        int((((signals[0] >= 0) != (signals[1] >= 0)) & different).sum()),
        round(1e6 * float(box["mass"])),
        int((orig_act != changed).sum()),
    ]
    box["different"] = 0
    box["cost"] = [
        int(req.sum() // 2),
        int(req.sum() // 2 - switched.sum()),
        len(idx),
        int((t == 0).sum()),
        int(r.sum()),
        int(req.sum()),
        1,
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
        res, aligned, _, mass, ind = mixed(seed, old, R, F, M, obs, dense, not dense)
        np.testing.assert_allclose(a, aligned, atol=2e-12, rtol=0)
        if dense:
            box["dense"] = res
            np.testing.assert_allclose(res, box["res"], atol=2e-12, rtol=0)
        if not dense:
            from rtm_repair_memodaydory_pineheathpipit import residual

            reduced = residual(state, old, R, M, obs, a)[0]
            box.update(
                res=res,
                mass=mass,
                independent=ind,
                reduced=reduced,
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
        info["extra_changes"] = []

        def extras(name):
            dit = np.where(req, box[name], pred["fourfree"]) == target
            main = pred["prepair"] == target
            win = main.reshape(-1, 2).all(1)
            a0 = dit.reshape(-1, 2)
            other = a0.all(1)
            info["extra_changes"].extend([count(win & ~other), count(~win & other)])
            for mask in (
                ~groups.astype(bool),
                groups.astype(bool),
                req & record["held"] & groups.astype(bool),
            ):
                info["extra_changes"].extend(
                    [count(main & ~dit & mask), count(~main & dit & mask)]
                )
            return [int(a0[:, 0].sum()), int(a0[:, 1].sum()), int(a0.all(1).sum())]

        info["ablation"] = [*extras("zero"), *extras("attenuate"), *extras("wide")]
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
