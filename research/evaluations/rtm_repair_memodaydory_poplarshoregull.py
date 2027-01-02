"""Learn row decisions using development utilities for pairs of downstream requests."""

import json
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_brighthavenwren import agent, coeff, core, design, ledger

SEEDS = range(223301001, 223301005)
EXTRA = ("aligned", "latepick", "bothfirst", "latefirst", "pairout", "half", "endpair")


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
    p = [coeff(X, col) for col in Y.T] + [
        np.r_[Y[:, 0].mean(), np.zeros(X.shape[1] - 1)]
    ]
    return p, [
        len(Y),
        *[(Y[:, j] > 0).sum().item() for j in range(3)],
        *[(Y[:, j] < 0).sum().item() for j in range(3)],
    ]


def trial(seed, k, t, r, par, n=256):
    par, diagnostics = par
    box = {}
    original = core.gate.observe

    def interpret(key, state, R, F, M, obs, dense=False):
        old = state["old"]
        if key in ("static", "alignfree"):
            return agent.transfer(R, F, M, obs, old, dense, stay=key == "static")
        f, a, choice, wt, X = design(R, F, M, obs, old, dense)
        score = X @ par[0]
        take = np.round(score, 10) > 0
        late, coarse, constant = [np.round(X @ b, 10) > 0 for b in par[1:]]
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
        info["training"] = diagnostics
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
            rows = box["score"].reshape(2, -1)
            scores = rows[:, v.labels].sum((0, 2))
            box["late"] = np.repeat(
                np.round(scores.reshape(-1, 2).mean(1) / 10, 10) > 0, 2
            )
        return original(x, kind, req, v, op, wt, views, *args, **kwargs)

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(EXTRA)
        req = record["req"]
        f, a, mix = pred["four"], pred["aligned"], pred["protected"]
        late = np.where(box["late"], a, f)
        pred["pairout"] = late
        pred["endpair"] = np.where(box["late"], pred["alignfree"], pred["fourfree"])
        np.testing.assert_array_equal(mix, pred["directfit"])

        def pairs(q):
            return q.reshape(-1, 2).any(1)

        def count(q):
            return int(q.sum())

        info = kw["info"]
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

    with patch.object(core.gate, "observe", watch):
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
