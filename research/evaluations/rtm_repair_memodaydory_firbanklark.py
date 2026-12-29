"""Bind retained public reports to their parent version during correction."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_dewbrookwren as u
import rtm_repair_memodaydory_pineduskfinch as m
import rtm_repair_memodaydory_rainstonechat as net
from rtm_repair_memodaydory_ashwaterjay import b, calib, model
from rtm_repair_memodaydory_dewbrookwren import p
from rtm_repair_memodaydory_marigoldrail import split
from rtm_repair_memodaydory_pineduskfinch import a, d, g, h
from rtm_repair_memodaydory_sandydalelark import Archive, history

SEEDS = range(204101001, 204101005)


def incident(seed, k):
    R, F, clean = history(seed, k)
    key, shadow = u.wiring(seed)
    wrong = (F[..., key] ^ F[..., shadow]).ravel()
    top = np.argsort(-R.reshape(len(clean), -1), axis=1, kind="stable")[:, :2]
    i, j = top[:, 0, None], top[:, 1, None]
    bad = np.where(
        wrong[:, None], np.where(clean == i, j, np.where(clean == j, i, clean)), clean
    )
    ids = np.flatnonzero((bad != clean).ravel())
    assert len(ids) > 1
    return R, F, bad, clean, ids


def anchor(parent, public):
    return np.packbits(parent == public)


def unpack(mask, size):
    return np.unpackbits(mask, count=size).astype(bool)


def changes(seed, k):
    R, F, bad, clean, ids = incident(seed, k)
    log = Archive(R, F, bad)

    def write(ix, target):
        log.revise(ix, log.epoch[ix], log.events[ix], target.ravel()[ix])

    versions = []
    for j in range(6):
        if j in (1, 2):
            write(ids[:1], clean if j == 1 else bad)
        if j >= 3:
            write(ids, clean if j != 4 else bad)
        if j == 1:
            try:
                log.revise(
                    ids[:2],
                    np.zeros(2, int),
                    bad.ravel()[ids[:2]],
                    clean.ravel()[ids[:2]],
                )
            except ValueError:
                pass
            else:
                raise AssertionError("conflict accepted")
        expect = (clean if j in (3, 5) else bad).ravel().copy()
        if j == 1:
            expect[ids[0]] = clean.ravel()[ids[0]]
        np.testing.assert_array_equal(log.events, expect)
        fit = log.fit()
        full = log.refit()
        assert fit[0] == full[0]
        np.testing.assert_allclose(fit[1], full[1], atol=2.0e-12, rtol=0)
        if j >= 2 and j != 3:
            comp = versions[0 if j != 5 else 3][0]
            assert comp[0] == fit[0]
            np.testing.assert_array_equal(comp[1], fit[1])
        versions.append((fit, full))
    return versions, len(ids)


def choose(seed, k, R, F, meta, obs, prior):
    fresh = u.discover(R, meta, obs)
    gate, prob = net.fit(R, meta, obs, prior)
    signs = net.apply(F, gate)
    return signs, prob, fresh, {}, {}


def study_one(seed, k, trained, n=256, chooser=choose):
    log = {}
    state = {}

    def build(z, idx):
        prior, _ = u.past(z, idx)
        R, F, meta, law, ask, score = u.circuit(z, idx)
        obs = u.collect(z, R, ask)
        signs, prob, fresh, alt, extra = chooser(z, idx, R, F, meta, obs, prior)
        versions, count = changes(z, idx)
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
                parent = anchor(ans, pub)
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
        return log

    report = a.c.b.a.report

    def scored(target, groups, pred, **kw):
        row = report(target, groups, pred, **kw)
        row["info"]["verification"] = state["check"]()
        for key in tuple(pred):
            row["info"]["safe" + key] = calib.paired(
                target, groups, pred, "protected", key
            )
            if key in ("frozen",):
                assert row["info"]["safe" + key][3] == 0
        np.testing.assert_array_equal(pred["guarddirect"], pred["protected"])
        return row

    with (
        patch.object(m.initial_policy.base, "table", b.w.c.isolated.first),
        patch.object(a.c.b.a, "report", scored),
    ):
        return m.trial(seed, k, trained, n, builder=build, diagnostic=read)


def trial(seed, k, trained, n=256):
    return study_one(seed, k, trained, n)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
