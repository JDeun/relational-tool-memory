"""Route before the next transport and replay corrected rows without re-querying."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_pineduskfinch as m
import rtm_repair_memodaydory_riverstoneswift as r
from rtm_repair_memodaydory_ashwaterjay import b, calib, model
from rtm_repair_memodaydory_pineduskfinch import a, d, g, h, t
from rtm_repair_memodaydory_riverstoneswift import p

SEEDS = range(201301001, 201301005)
CODES = 2 ** np.arange(6)
GRID = p.design((np.arange(64)[:, None] & CODES) > 0).astype(np.int64)
U, V, W = np.array(
    [(u, v, w) for u in range(1, 22) for v in range(1, 22) if v != u for w in (1, -1)]
).T


class Ledger:
    def __init__(self, size, obs):
        self.events = tuple(arr.copy() for arr in obs)
        self.hist = np.zeros((size, 64, 3), np.int64)
        self.accumulate(np.arange(len(obs[0])), 1)

    def accumulate(self, ids, amount):
        bits, row, y = self.events
        np.add.at(self.hist, (row[ids], bits[ids] @ CODES, y[ids] + 1), amount)

    def revise(self, ids, old, new):
        bits = self.events[0]
        if (
            np.unique(ids).size != len(ids)
            or np.any(ids < 0)
            or np.any(ids >= len(bits))
            or not np.array_equal(old, bits[ids])
            or new.shape != old.shape
            or new.dtype != bits.dtype
        ):
            raise ValueError("duplicate, invalid or stale record")
        self.accumulate(ids, -1)
        bits[ids] = new
        self.accumulate(ids, 1)


def evidence(R, hist, strength=0.8):
    rank, gap = p.context(R)
    sums = np.sort(R.reshape(len(rank), -1), axis=1)[:, -2:].sum(1)
    b0 = strength * gap / sums
    x = np.arctanh(b0)
    y = np.arctanh(0.4 * b0)
    signed = (hist[:, :, 2] - hist[:, :, 0]) @ GRID
    total = hist[:, :, 2] + hist[:, :, 0]
    first = x[:, None] * signed
    rest = ((x + y) * 0.5)[:, None] * signed[:, U] + ((x - y) * 0.5)[:, None] * signed[
        :, V
    ] * W
    constant = np.log1p(-b0 * b0) * 0.5
    small = np.log1p(-((0.4 * b0) ** 2)) * 0.5
    common = (constant + small) @ total.sum(1) * 0.5
    counts = (constant - small) @ total * 0.5
    gram = GRID.T @ (counts[:, None] * GRID)
    beta, prior = r.dictionary()
    offset = (
        np.log(prior)
        + np.r_[np.full(22, constant @ total.sum(1)), common + W * gram[U, V]]
    )
    weight = np.exp(offset - offset.max())
    order = np.argsort(rank)
    return np.column_stack((first, rest))[order], weight / weight.sum(), beta, order


def estimate(R, F, hist, strength=0.8):
    delta, prior, beta, order = evidence(R, hist, strength)
    post = r.belief(delta, prior, 1.25 / len(order))
    w = np.empty((len(order), 22))
    w[order] = strength * (post[:, 0] - post[:, 1]) @ beta
    return np.einsum("ij,ij->i", p.design(F.reshape(-1, 6)), w)


def split(v, op, wt, z, L, H, late=False):
    tool = h.a.f.channels(v._replace(u=np.ones_like(v.u)), op)
    raw = np.zeros((2, len(v.u), L.shape[1]))
    for j in (0, 1):
        np.put_along_axis(raw[j], v.labels, tool[j] * wt[j, :, None], axis=1)
    q = 0.5 * (1.0 - z.reshape(L.shape[:2]))[:, None, :]
    left, right = raw * (1.0 - q), raw * q
    if late:
        rate = right.sum((0, 2)) / raw.sum((0, 2))
        out = (raw @ L).sum(0) * (1.0 - rate[:, None]) + (raw @ H).sum(0) * rate[
            :, None
        ]
    else:
        out = (left @ L + right @ H).sum(0)
    out *= v.u[:, None]
    out[np.arange(len(out)), g.public(v)] += (1.0 - v.u) * raw.sum((0, 2))
    return out


def correct(R, F, obs):
    bits = obs[0].copy()
    ids = np.arange(192)
    bits[ids, 1], bits[ids, 2] = bits[ids, 2], bits[ids, 1]
    ledger = Ledger(F.size // 6, (bits, *obs[1:]))
    saved = []
    for j in range(4):
        if j:
            old, new = (bits, obs[0]) if j % 2 else (obs[0], bits)
            ledger.revise(ids, old[ids], new[ids])
        if j < 2:
            full = Ledger(F.size // 6, ledger.events)
            np.testing.assert_array_equal(ledger.hist, full.hist)
            z = estimate(R, F, ledger.hist)
            external = r.fit(R, F, ledger.events)
            np.testing.assert_allclose(z, external, atol=2e-12, rtol=0)
            saved.append((z, external, ledger.hist.copy(), ledger.events[0].copy()))
        else:
            z, _, hist, events = saved[j - 2]
            np.testing.assert_array_equal(hist, ledger.hist)
            np.testing.assert_array_equal(events, ledger.events[0])
            np.testing.assert_array_equal(z, estimate(R, F, ledger.hist))
    return saved


def study_one(seed, k, trained, n=256, site=p.site, correction=correct):
    log = {}
    state = {}

    def build(z, idx):
        history = b.w.experience(z, idx, 0.45)
        R, F, law, ask, score = site(z, idx)
        obs = p.collect(z, R, ask)
        versions = correction(R, F, obs)
        (bad, *_), (good, replay, *_) = versions
        L, H = p.branches(R, history)
        _, other = p.tables(R, F, history, None)
        state.update(
            L=L,
            H=H,
            bad=bad,
            good=good,
            replay=replay,
            check=score,
            tables=[other[key] for key in ("pooled", "observed", "plain")],
        )
        other.update(
            complete=p.route(L, H, good),
            complement=p.route(L, H, np.full_like(good, good.mean())),
            reference=p.route(L, H, -good),
        )
        log["probe"] = [
            0,
            len(obs[2]),
            int((np.sign(bad) != np.sign(good)).sum()),
            len(good),
        ]
        return p.route(L, H, bad), law, other

    def read(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
        op = trained[1][2]
        wt = m.weights(w, coef, act, y)
        pub = g.public(v)
        lock = np.any(
            np.stack([pred[key] for key in ("pooled", "observed", "plain")]) == pub,
            axis=0,
        )

        def guard(score):
            return model.e.legacy.guard(score, np.where(lock, pub, -1), pub)[0]

        L, H = state["L"], state["H"]
        ans = []
        for key in ("bad", "good", "bad", "good"):
            z = state[key]
            unrolled = a.c.mix(h.project(v, op, p.route(L, H, z), True), wt)
            routed = split(v, op, wt, z, L, H)
            np.testing.assert_allclose(routed, unrolled, atol=2.0e-12, rtol=0)
            out = guard(routed)
            np.testing.assert_array_equal(out, guard(unrolled))
            ans.append(out)
        np.testing.assert_array_equal(ans[:2], ans[2:])
        z = state["good"]
        chosen, direct, mask, pool, _ = model.e.constrained(
            v, op, p.route(L, H, z), state["tables"], wt
        )
        np.testing.assert_array_equal(chosen, ans[1])
        np.testing.assert_array_equal(lock, mask)

        def dense(gate):
            return guard(a.c.mix(h.project(v, op, p.route(L, H, gate), True), wt))

        external = dense(state["replay"])
        np.testing.assert_array_equal(external, chosen)
        edit = model.e.constrained(
            v, op, p.route(L, H, z), state["tables"], m.weights(t.edit(w), coef, act, y)
        )[0]
        pred.update(
            protected=ans[1],
            guarddirect=direct,
            guardedit=edit,
            poolonly=pool,
            guardfull=external,
            guardcomp=guard(split(v, op, wt, z, L, H, True)),
            guardref=dense(-z),
            frozen=ans[0],
            erased=guard(a.c.mix(h.project(v, op, state["tables"][1]), wt)),
        )
        log["locks"] = [
            int((q & req).sum())
            for q in (
                lock,
                ans[0] != ans[1],
                chosen != edit,
                chosen != pred["guardcomp"],
            )
        ]
        return log

    report = a.c.b.a.report

    def scored(target, groups, pred, **kw):
        row = report(target, groups, pred, **kw)
        row["info"]["verification"] = state["check"](state["good"])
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
