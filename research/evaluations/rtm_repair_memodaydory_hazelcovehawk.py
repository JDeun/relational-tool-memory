"""Bound the omitted interactions before dispatching unresolved requests."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_pearlwoodswift as e
from rtm_repair_memodaydory_hillbanksnipe import (
    a,
    b,
    calib,
    changes,
    d,
    g,
    h,
    m,
    model,
    p,
    sensor,
    split,
    u,
    unpack,
)

SEEDS = range(206301001, 206301005)
CAPS = (1, 8, 64, 512, 4096)


def dictionary(F, M, prior, levels):
    energy = sum(z[0] for z in levels) / 1.68
    energy[prior] += np.log(7.0)
    prob = np.exp(energy - energy.max())
    prob /= prob.sum()
    size = prob * np.maximum(*[abs(l) + abs(r) for _, l, r in levels])
    idx = np.argsort(-size.ravel(), kind="stable")
    tail = np.cumsum(size.ravel()[idx][::-1])[::-1]
    beta = np.zeros((2, len(M.T), 42))
    design = e.net.design(F.reshape(-1, 6))
    last = 0
    for cap in CAPS:
        x, j = np.unravel_index(idx[last:cap], prob.shape)
        for side, (_, left, right) in enumerate(levels):
            np.add.at(beta[side], (x, e.joint.I[j]), prob[x, j] * left[x, j])
            np.add.at(beta[side], (x, e.joint.J[j]), prob[x, j] * right[x, j])
        selected = beta[M.T.astype(int), np.arange(M.shape[1])[:, None]].sum(0)
        score = (design * selected).sum(1)
        yield cap, score, tail[cap] + 1.0e-10
        last = cap


def bounds(v, factor, L, H, score, tail):
    mid = score.clip(-1.0, 1.0)
    delta = np.maximum(
        mid - (score - tail).clip(-1.0, 1.0), (score + tail).clip(-1.0, 1.0) - mid
    )
    spread = delta.reshape(L.shape[:2]) * np.max(abs(L - H), axis=2) * 0.5
    return sum((factor[j] * spread[j, v.labels]).sum(1) for j in (0, 1)) + 1.0e-11


def decisive(prob, lock, pub, uncertainty):
    winner = np.where(lock, pub, prob.argmax(1))
    ix = np.arange(len(pub)), winner
    lo = prob[ix] - uncertainty
    p = prob.copy()
    p[ix] = -np.inf
    gap = lo - (p.max(1) + uncertainty)
    safe = (lo > 0.0) & (
        lock | ((gap > 0.0) & (gap * lo[np.arange(len(pub)) ^ 1] > 2.0e-12))
    )
    return winner, np.repeat(safe.reshape(-1, 2).all(1), 2)


def certified(v, factor, L, H, lock, public, request, stream, full, answer):
    # The three ordinary locks and both parent decisions are already known.
    left = request.copy()
    out = public.copy()
    fixed = left & np.repeat(lock.reshape(-1, 2).all(1), 2)
    left &= ~fixed
    stats = [int(request.sum() // 2), int(fixed.sum() // 2)]
    cost = 0

    for cap, score, tail in stream:
        rad = bounds(v, factor, L, H, score, tail)
        if not left.any():
            stats.append(0)
            continue
        approx = p.route(L, H, score.clip(-1.0, 1.0))
        prob = model.e.expand(v, factor, approx, left)
        cost += len(prob)
        win, ok = decisive(prob, lock[left], public[left], rad[left])
        ids = np.flatnonzero(left)[ok]
        np.testing.assert_array_equal(win[ok], answer[ids])
        out[ids] = win[ok]
        left[ids] = False
        stats.append(len(ids) // 2)

    stats.extend([int(left.sum() // 2), int((cost + left.sum()) // 2)])
    assert sum(stats[1:-1]) == stats[0]
    if left.any():
        remaining = model.e.expand(v, factor, full, left)
        out[left] = model.e.legacy.guard(
            remaining, np.where(lock[left], public[left], -1), public[left]
        )[0]
    np.testing.assert_array_equal(out[request], answer[request])
    return stats


def study_one(seed, k, trained, n=256, experiment=sensor, editor=changes):
    log = {}
    state = {}

    def build(z, idx):
        prior, _ = u.past(z, idx)
        R, F, meta, law, ask, score = u.circuit(z, idx)
        obs = u.collect(z, R, ask)
        M = e.joint.c.b.augment(meta)
        levels = e.joint.paired(R, M, obs)
        signs, prob = e.joint.predict(F, M, prior, levels, "mix")
        fresh = u.discover(R, meta, obs)
        state["stream"] = lambda: dictionary(F, M, prior, levels)
        sparse, _, _, alt, extra = e.choose(z, idx, R, F, meta, obs, prior)
        alt["pursuit"] = sparse
        del alt["paired"]
        for cap, value, bound in state["stream"]():
            assert float(np.max(abs(value.clip(-1.0, 1.0) - signs))) <= bound
            if cap in (1, 64, 512):
                alt["top" + str(cap)] = value.clip(-1.0, 1.0)
        versions, count = editor(z, idx)
        log.update(extra)
        log["events"] = [count, int(versions[0][0][0] != versions[3][0][0])]
        state["alt"] = alt

        def tables(hist):
            L, H = p.branches(R, hist)
            _, refs = p.tables(R, F, hist, None)
            return (
                L,
                H,
                p.route(L, H, signs),
                [refs[x] for x in ("pooled", "observed", "plain")],
            )

        views = [(tables(fit), tables(full)) for fit, full in versions]
        state.update(
            views=views,
            check=lambda: score(signs, prior, int(prob.argmax()), fresh),
            z=signs,
        )
        L, H, S, refs = views[3][0]
        other = {
            "pooled": refs[0],
            "observed": refs[1],
            "plain": refs[2],
            "complete": S,
            "complement": p.route(L, H, np.full_like(signs, signs.mean())),
            "reference": p.route(L, H, -signs),
        }
        log["probe"] = [
            768,
            len(obs[2]),
            int(versions[0][0][0] != versions[3][0][0]),
            len(signs),
        ]
        return views[0][0][2], law, other

    def read(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
        op = trained[1][2]
        wt = m.weights(w, coef, act, y)
        pub = g.public(v)
        answers = []
        views = state["views"]
        z = state["z"]
        original = v
        revised, options, report = experiment(
            ctx[3], trained[1][0], req, original, op, wt, views
        )
        log["review"] = report

        def changed(u1):
            view = original._replace(u=u1)

            def decision(j):
                _, _, T, refs = views[j][0]
                return model.e.constrained(view, op, T, refs, wt, False)

            old, _ = decision(0)
            res, locks = decision(3)
            pick = model.e.conditional(
                view,
                model.e.factors(view, op, wt),
                views[3][0][2],
                locks | (old == pub),
            )
            return pick, res, old

        for name, u1 in options.items():
            pred[name], raw0, old0 = changed(u1)
            if name == "unchecked":
                pred.update(original=old0, unlocked=raw0)
        v = original._replace(u=revised)
        factor = model.e.factors(v, op, wt)

        def guard(score, mask):
            return model.e.legacy.guard(score, np.where(mask, pub, -1), pub)[0]

        def dense(table):
            return a.c.mix(h.project(v, op, table, True), wt)

        for j, ((left, right, active, tables), (_, _, replay, external)) in enumerate(
            views
        ):
            ans, mask = model.e.constrained(v, op, active, tables, wt, False)
            ref, lock = model.e.constrained(v, op, replay, external, wt, False)
            np.testing.assert_array_equal(mask, lock)
            np.testing.assert_array_equal(ans, ref)
            if j == 0:
                parent = np.packbits((ans == pub) | (pred["original"] == pub))
                carry = unpack(parent, len(pub))
            retain = carry if j in (1, 3, 5) else np.zeros_like(carry)
            use = mask | retain
            selected = model.e.conditional(v, factor, active, use)
            ext = guard(dense(replay), lock | retain)
            out = split(v, op, wt, z, left, right)
            branch = guard(out, use)
            np.testing.assert_array_equal(selected, ext)
            np.testing.assert_array_equal(selected, branch)
            assert np.all(selected[retain] == pub[retain])
            answers.append((selected, mask, ext, ans))
        for j, hist in ((0, 2), (0, 4), (3, 5)):
            np.testing.assert_array_equal(answers[j], answers[hist])
        L, H, new, _controls = views[3][0]
        chosen, mask, ext, raw = answers[3]
        frozen = answers[0][0]
        np.testing.assert_array_equal(frozen, answers[0][3])
        direct = guard(dense(new), mask | carry)
        weak = guard(dense(new), mask | answers[0][1])
        pred.update(
            protected=chosen,
            guarddirect=direct,
            guardfull=ext,
            guardcomp=guard(split(v, op, wt, z, L, H, True), mask | carry),
            guardref=raw,
            frozen=frozen,
            weak=weak,
            overwrite=np.where(carry, pub, raw),
            backward=guard(dense(p.route(L, H, -z)), mask | carry),
            erased=guard(dense(S), mask | carry),
        )
        for name, other in state["alt"].items():
            pred[name] = guard(dense(p.route(L, H, other)), mask | carry)
        log["locks"] = [
            int((q & req).sum())
            for q in (
                carry,
                mask,
                carry & ~mask,
                (frozen != chosen),
                (frozen != answers[1][0]),
                (raw != chosen),
                (weak != chosen),
                (pred["overwrite"] != chosen),
            )
        ]
        log["retained"] = [parent.nbytes]
        log["cert"] = certified(
            v, factor, L, H, mask | carry, pub, req, state["stream"](), new, chosen
        )
        return log

    report = a.c.b.a.report

    def scored(target, groups, pred, **kw):
        row = report(target, groups, pred, **kw)
        row["info"]["verification"] = state["check"]()
        for key in tuple(pred):
            row["info"]["safe" + key] = calib.paired(
                target, groups, pred, "protected", key
            )
            if key in ("frozen", "original"):
                assert row["info"]["safe" + key][3] == 0
        np.testing.assert_array_equal(pred["guarddirect"], pred["protected"])
        return row

    with (
        patch.object(m.initial_policy.base, "table", b.w.c.isolated.first),
        patch.object(a.c.b.a, "report", scored),
    ):
        return m.trial(seed, k, trained, n, builder=build, diagnostic=read)


def trial(seed, k, trained, n=256):
    with patch.object(u, "circuit", e.circuit):
        return study_one(seed, k, trained, n)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
