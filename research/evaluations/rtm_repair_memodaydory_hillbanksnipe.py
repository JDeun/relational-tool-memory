"""Guard the observed parent before asking for additional evidence."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_ambergrovetern as expected
import rtm_repair_memodaydory_coralbrooklark as core
from rtm_repair_memodaydory_coralbrooklark import (
    a,
    b,
    calib,
    changes,
    choose,
    d,
    g,
    h,
    m,
    model,
    p,
    split,
    u,
    unpack,
)

SEEDS = range(205701001, 205701005)


def sensor(x, kind, req, v, op, wt, views):
    f, y = x.task.flag, x.task.ans
    _, _, table, refs = views[0][0]
    initial = core.model.e.constrained(v, op, table, refs, wt, False)[0]
    allow = req & (initial != g.public(v))
    cap, gain = expected.schedule(x, kind, allow, v, op, wt, table, 0.001)
    eligible = cap > 0
    _old, cur, first, changed, count = core.revisit(x, kind, eligible, cap)

    def val(q):
        return core.prob(f, y, kind, q)

    alt = {
        "unchecked": v.u,
        "once": val(first),
        "copied": val(np.ones_like(cur)),
        "separate": val(np.zeros_like(cur)),
    }
    assert not np.any(count[~allow])
    report = [
        int(z.sum()) for z in (req, eligible, count > 0, count, changed, count > 1)
    ]
    report.extend(
        [
            int(cap.sum()),
            int(np.rint(gain.sum() * 1.0e6)),
            int(((f == y) & (count > 0)).sum()),
        ]
    )
    return val(cur), alt, report


def study_one(
    seed, k, trained, n=256, chooser=choose, experiment=sensor, editor=changes
):
    log = {}
    state = {}

    def build(z, idx):
        prior, _ = u.past(z, idx)
        R, F, meta, law, ask, score = u.circuit(z, idx)
        obs = u.collect(z, R, ask)
        signs, prob, fresh, alt, extra = chooser(z, idx, R, F, meta, obs, prior)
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
    return study_one(seed, k, trained, n)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
