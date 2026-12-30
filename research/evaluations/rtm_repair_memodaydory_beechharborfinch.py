"""Validate relaxation of protected public answers before revealing request types."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_cedarheathwren as router
import rtm_repair_memodaydory_hillbanksnipe as plan
import rtm_repair_memodaydory_sunwardwillow as ledger
from rtm_repair_memodaydory_amberstreamfinch import agent, core

SEEDS = range(214301001, 214301005)
OPTIONS = ("unitrelease", "tworelease", "fourrelease", "protected")
ADDED = (*OPTIONS[:3], "picked", "jointchoice", "noprobechoice")


def variants(P, pub, ordinary, base, mode):
    row = np.arange(len(base))
    allowed = base == pub
    alt = P.copy()
    alt[row, pub] = -np.inf
    other = alt.argmax(1)
    q = P[row, base]
    m = P[row, other]
    penalty = (1.0, 2.0, 4.0, np.inf)[mode] - 1
    if not np.isfinite(penalty):
        return base.copy(), base.copy()
    delta = penalty * ordinary
    single = np.where(allowed & (m - q > delta + 1.0e-12), other, base)
    q0, q1 = q[::2], q[1::2]
    m0, m1 = m[::2], m[1::2]
    a, b = delta[::2], delta[1::2]
    scores = np.column_stack([q0 * q1, m0 * q1 - a, q0 * m1 - b, m0 * m1 - a - b])
    scores[~allowed[::2], 1] = -np.inf
    scores[~allowed[1::2], 2] = -np.inf
    scores[~(allowed[::2] & allowed[1::2]), 3] = -np.inf
    ids = (scores >= scores.max(1, keepdims=True) - 1.0e-12).argmax(1)
    take = ((ids[:, None] >> np.arange(2)) & 1).ravel().astype(bool)
    return single, np.where(take, other, base)


def trial(s, k, trained, rate, params, mode, n=256):
    tape = {}
    original = core.gate.observe

    def watch(x, kind, req, v, op, wt, views, *args, **kw):
        out = original(x, kind, req, v, op, wt, views, *args, **kw)
        tape.update(
            pub=plan.g.public(v),
            live=v._replace(u=out[0]),
            before=v,
            op=op,
            wt=wt,
            views=views,
        )
        return out

    def decide(view, table, base, policy):
        atoms = plan.model.e.factors(view, tape["op"], tape["wt"])
        scores = plan.model.e.expand(view, atoms, table, np.ones(len(base), bool))
        np.testing.assert_allclose(scores.sum(1), 1, rtol=0, atol=2.0e-12)
        return scores, *variants(scores, tape["pub"], 1 - view.u, base, policy)

    real = plan.m.trial

    def wrap(*args, **kw):
        diag = kw["diagnostic"]

        def read(seed, j, fit, w, v, coef, act, y, S, pred, ctx, req):
            log = diag(seed, j, fit, w, v, coef, act, y, S, pred, ctx, req)
            pub = tape["pub"]
            live = tape["live"]
            tables = tape["views"]
            chosen = pred["protected"]
            P, pick, both = decide(live, tables[3][0][2], chosen, mode)
            for step, which in ((3, 1), (5, 0), (5, 1)):
                Q, test, pair = decide(live, tables[step][which][2], chosen, mode)
                np.testing.assert_allclose(P, Q, rtol=0, atol=2.0e-12)
                np.testing.assert_array_equal(pick, test)
                np.testing.assert_array_equal(pair, both)
            for i, key in enumerate(OPTIONS[:3]):
                pred[key] = variants(P, pub, 1 - live.u, chosen, i)[0]
            pred["picked"] = pick
            pred["jointchoice"] = both
            pred["noprobechoice"] = decide(v, tables[3][0][2], pred["unchecked"], mode)[
                1
            ]
            np.testing.assert_array_equal(pick, pred[OPTIONS[mode]])
            assert np.all(chosen[pick != chosen] == pub[pick != chosen])
            log["release"] = (
                [int(mode == i) for i in range(4)]
                + [
                    int(np.sum(req & (pred[k0] != chosen)))
                    for k0 in (*OPTIONS[:3], "picked", "jointchoice")
                ]
                + [int(np.sum(req & (pick != both)))]
            )
            return log

        kw["diagnostic"] = read
        return real(*args, **kw)

    compare = agent.compare

    def replace(*args, **kw):
        extra = kw["after"]

        def after(target, groups, pred, values, record, state):
            extra(target, groups, pred, values, record, state)
            record["compare"].extend(ADDED)
            values["info"]["transitions"] = ledger.changes(
                target, groups, pred, tape["pub"]
            )

        kw.update(controls=(), after=after)
        return compare(*args, **kw)

    with (
        patch.object(core.gate, "observe", watch),
        patch.object(plan.m, "trial", wrap),
        patch.object(agent, "compare", replace),
    ):
        return router.trial(s, k, trained, rate, params, n)


def choose(rows):
    def merit(key):
        old = np.sum([x["info"]["safe" + key] for x in rows], axis=0)
        if old[2] > 0:
            return -np.inf
        return old[5] - old[4]

    return max(range(4), key=lambda j: (merit(OPTIONS[j]), j))


def batch(s):
    params = router.train(s)
    dev = core.batch(s + 4, lambda z, k, w, r: trial(z, k, w, r, params, 3, 64))[1]
    mode = choose(dev)
    return core.batch(s, lambda z, k, w, r: trial(z, k, w, r, params, mode))


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
