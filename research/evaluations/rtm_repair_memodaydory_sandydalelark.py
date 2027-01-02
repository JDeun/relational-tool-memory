"""Refit the historical transport whenever logged events have been corrected."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_dewbrookwren as u
import rtm_repair_memodaydory_pineduskfinch as m
import rtm_repair_memodaydory_rainstonechat as net
from rtm_repair_memodaydory_ashwaterjay import b, calib, model
from rtm_repair_memodaydory_dewbrookwren import p
from rtm_repair_memodaydory_marigoldrail import split
from rtm_repair_memodaydory_pineduskfinch import a, d, g, h, t

SEEDS = range(202901001, 202901005)


def history(seed, k):
    key, shadow = u.wiring(seed)
    R, law = m.observed(seed + 6000, k, 32, 0.16)
    rng = np.random.default_rng(seed + 10000)
    F = rng.choice([False, True], size=(*R.shape[:2], 6))
    F[..., shadow] = np.where(
        rng.random(F.shape[:2]) < 0.45, F[..., key], F[..., shadow]
    )
    flip = F[..., key] ^ (rng.random(F.shape[:2]) < 0.06)
    chan = np.where(flip[..., None], u.swap(law), law)
    draw = u.stream(seed, 0)
    events = np.array(
        [draw.choice(R.shape[-1], size=256, p=v) for v in chan.reshape(-1, R.shape[-1])]
    )
    return R, F, events


class Archive:
    def __init__(self, R, F, events):
        self.R, self.F = R, F
        self.width = R.shape[-1]
        self.events = events.ravel().copy()
        self.epoch = np.zeros_like(self.events)
        self.count = np.zeros((len(events), self.width), dtype=np.int64)
        np.add.at(self.count, (np.arange(len(self.events)) // 256, self.events), 1)
        self.X = m.features(R).reshape(-1, self.width, 4)
        self.selector = np.vstack(
            [F.reshape(-1, 6).T, ~F.reshape(-1, 6).T, np.ones(len(events), bool)]
        )
        self.grams = self.selector @ (self.X.transpose(0, 2, 1) @ self.X).reshape(
            -1, 16
        )
        self.response = np.zeros((len(events), 4))
        self.refresh(np.arange(len(events)))

    def refresh(self, ids):
        residual = self.count[ids] / 256.0 - self.R.reshape(-1, self.width)[ids]
        self.response[ids] = np.einsum("ijk,ij->ik", self.X[ids], residual)

    def revise(self, ids, revisions, before, after):
        if (
            ids.ndim != 1
            or not len(ids)
            or any(
                arr.shape != ids.shape or arr.dtype.kind != "i"
                for arr in (ids, revisions, before, after)
            )
            or np.any(ids < 0)
            or np.any(ids >= self.events.size)
            or np.unique(ids).size != len(ids)
            or np.any(after < 0)
            or np.any(after >= self.width)
        ):
            raise ValueError("invalid correction")
        if not np.array_equal(self.epoch[ids], revisions) or not np.array_equal(
            self.events[ids], before
        ):
            raise ValueError("stale correction")
        rows = ids // 256
        np.add.at(self.count, (rows, before), -1)
        np.add.at(self.count, (rows, after), 1)
        self.events[ids] = after
        self.epoch[ids] += 1
        self.refresh(np.unique(rows))

    def fit(self):
        coeff = np.linalg.solve(
            self.grams.reshape(-1, 4, 4) + np.eye(4),
            (self.selector @ self.response)[..., None],
        )[..., 0]
        fits = [(coeff[j + 6], coeff[j], coeff[-1]) for j in range(6)]
        freq = self.count.reshape(self.R.shape) / 256.0
        loss = [
            np.square(freq - b.w.c.shift.predict(self.R, self.F[..., j], fit)).sum()
            for j, fit in enumerate(fits)
        ]
        j = int(np.flatnonzero(loss <= np.min(loss) + 1.0e-12)[0])
        return j, fits[j]

    def refit(self):
        y = np.array(
            [
                np.bincount(row, minlength=self.width)
                for row in self.events.reshape(-1, 256)
            ]
        )
        np.testing.assert_array_equal(self.count, y)
        fits, ids = b.w.c.candidates(self.R, self.F, y.reshape(self.R.shape) / 256.0)
        return int(ids[0]), fits[ids[0]]


def changes(seed, k):
    R, F, clean = history(seed, k)
    bad = clean.copy()
    bad[::3] = (bad[::3] + 1) % R.shape[-1]
    log = Archive(R, F, bad)
    ids = np.arange(clean.size).reshape(clean.shape)[::3].ravel()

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
        np.testing.assert_array_equal(
            log.events[1:], (clean if j in (3, 5) else bad).ravel()[1:]
        )
        assert log.events[0] == (clean if j in (1, 3, 5) else bad)[0, 0]
        fit = log.fit()
        full = log.refit()
        assert fit[0] == full[0]
        np.testing.assert_allclose(fit[1], full[1], atol=2.0e-12, rtol=0)
        if j >= 2 and j != 3:
            comp = versions[0 if j != 5 else 3][0]
            assert comp[0] == fit[0]
            np.testing.assert_array_equal(comp[1], fit[1])
        versions.append((fit, full))
    return versions


def study_one(seed, k, trained, n=256):
    log = {}
    state = {}

    def build(z, idx):
        prior, _ = u.past(z, idx)
        R, F, meta, law, ask, score = u.circuit(z, idx)
        obs = u.collect(z, R, ask)
        fresh = u.discover(R, meta, obs)
        gate, prob = net.fit(R, meta, obs, prior)
        signs = net.apply(F, gate)
        versions = changes(z, idx)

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
        for (left, right, active, tables), (_, _, replay, external) in views:
            ans, mask = model.e.constrained(v, op, active, tables, wt, False)
            ref, lock = model.e.constrained(v, op, replay, external, wt, False)
            np.testing.assert_array_equal(mask, lock)
            np.testing.assert_array_equal(ans, ref)
            out = split(v, op, wt, z, left, right)
            branch = model.e.legacy.guard(out, np.where(lock, pub, -1), pub)[0]
            np.testing.assert_array_equal(ans, branch)
            answers.append((branch, mask, ref))
        for j, hist in ((0, 2), (0, 4), (3, 5)):
            np.testing.assert_array_equal(answers[j], answers[hist])
        L, H, new, controls = views[3][0]
        chosen, direct, mask, pool, _ = model.e.constrained(v, op, new, controls, wt)
        np.testing.assert_array_equal(chosen, answers[3][0])

        def guard(score):
            return model.e.legacy.guard(score, np.where(mask, pub, -1), pub)[0]

        def dense(table):
            return guard(a.c.mix(h.project(v, op, table, True), wt))

        edit = model.e.constrained(
            v, op, new, controls, m.weights(t.edit(w), coef, act, y), False
        )[0]
        pred.update(
            protected=answers[3][0],
            guarddirect=direct,
            guardedit=edit,
            poolonly=pool,
            guardfull=answers[3][2],
            guardcomp=guard(split(v, op, wt, z, L, H, True)),
            guardref=dense(p.route(L, H, -z)),
            frozen=answers[0][0],
            erased=dense(S),
        )
        log["locks"] = [
            int((q & req).sum())
            for q in (
                mask,
                answers[0][0] != chosen,
                answers[0][0] != answers[1][0],
                answers[0][1] != mask,
                chosen != pred["guardcomp"],
            )
        ]
        return log

    report = a.c.b.a.report

    def scored(target, groups, pred, **kw):
        row = report(target, groups, pred, **kw)
        row["info"]["verification"] = state["check"]()
        for key in (
            "memory",
            "plain",
            "observed",
            "pooled",
            "poolonly",
            "guardcomp",
            "guardfull",
            "guardref",
            "frozen",
            "erased",
        ):
            row["info"]["safe" + key] = calib.paired(
                target, groups, pred, "protected", key
            )
            if key in ("plain", "observed", "pooled"):
                assert row["info"]["safe" + key][3] == 0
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
