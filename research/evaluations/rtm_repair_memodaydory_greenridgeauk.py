"""Test invariance of paired decisions to both possible binary readings."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_larchcoastjay as router
import rtm_repair_memodaydory_sunwardwillow as ledger
from rtm_repair_memodaydory_amberstreamfinch import agent, core
from rtm_repair_memodaydory_peartreewren import value

SEEDS = range(216301001, 216301005)


def difference(a, b, pair):
    return (a != b).reshape(-1, 2).any(1)[pair]


def trace(v, op, wt, views, before):
    e = core.gate.model.e
    pub = core.gate.g.public(v)
    facts = e.factors(v, op, wt)
    log = []
    for j, version in enumerate(views):
        _, _, table, refs = version[0]
        ans, mask = e.constrained(v, op, table, refs, wt, False)
        if j == 0:
            carry = (ans == pub) | (before == pub)
        fixed = mask | carry if j in (1, 3, 5) else mask
        chosen = e.conditional(v, facts, table, fixed)
        log.append((chosen, fixed))
    return log


def trial(s, k, trained, rate, model, n=256):
    original = core.gate.observe
    keys = ["lockedfree", "skipfree", "active"]
    tally = {}
    store = {}

    def watch(x, kind, req, v, op, wt, views, *args, **kw):
        key = keys[len(tally)]
        dispatch = core.gate.dispatch
        public = core.gate.g.public(v)

        def plan(view, op, wt, table, refs, request, choices):
            initial, ids, acts, profit = dispatch(
                view, op, wt, table, refs, request, choices
            )
            if key == "lockedfree":
                store.update(ids=ids, acts=acts, public=public, u=view.u)
            else:
                for a, b in (
                    (ids, store["ids"]),
                    (acts, store["acts"]),
                    (public, store["public"]),
                    (view.u, store["u"]),
                ):
                    np.testing.assert_array_equal(a, b)
            post = np.stack([value(view.u, *r) for r in choices])[acts, ids]
            if key == "lockedfree":
                return initial, ids, acts, profit
            if key == "skipfree":
                take = post > 1.0e-12
                return initial, ids[take], acts[take], profit[take]
            no, yes = [np.stack([arm[j] for arm in choices])[acts, ids] for j in (1, 2)]
            lower, upper = view.u.copy(), view.u.copy()
            lower[ids], upper[ids] = no, yes
            left = view._replace(u=lower)
            right = view._replace(u=upper)
            q = ids // 2
            # Only the initial view is available to this decision.
            before = core.gate.model.e.constrained(view, op, table, refs, wt, False)[0]
            low = trace(left, op, wt, views[:1], before)[0]
            high = trace(right, op, wt, views[:1], before)[0]
            parent = difference(low[0], high[0], q)
            locks = difference(low[1], high[1], q)
            same = (no == yes) & (no == view.u[ids])
            keep = parent | locks | ~same
            store.update(
                left=left,
                right=right,
                op=op,
                wt=wt,
                views=views,
                before=before,
                parent=parent,
                locks=locks,
                post=post,
                keep=keep,
                profit=profit,
            )
            return initial, ids[keep], acts[keep], profit[keep]

        with patch.object(core.gate, "dispatch", plan):
            out = original(x, kind, req, v, op, wt, views, *args, **kw)
        tally[key] = (out[0], len(out[3]), req, out[5])
        return out

    compare = agent.compare

    def prepare(*args, **kw):
        extra = kw["after"]

        def after(target, groups, pred, data, record, state):
            extra(target, groups, pred, data, record, state)
            info = data["info"]
            info["transitions"] = ledger.changes(target, groups, pred, store["public"])
            mask = tally["active"][2]
            count = lambda v: int(np.sum(v))
            accuracy = lambda u: count(mask & ((u > 0.5) == groups))
            ids = store["ids"]
            pair = ids // 2
            traces = [
                trace(
                    store[q], store["op"], store["wt"], store["views"], store["before"]
                )
                for q in ("left", "right")
            ]
            diffs = []
            for a, b in zip(*traces, strict=True):
                diffs.append(
                    [difference(x, y, pair) for x, y in zip(a, b, strict=True)]
                )
            diff = np.array(diffs)
            np.testing.assert_array_equal(diff[0, 0], store["parent"])
            for log in traces:
                for i, j in ((0, 2), (0, 4), (3, 5)):
                    for x, y in zip(log[i], log[j], strict=True):
                        np.testing.assert_array_equal(x, y)
            keep = store["keep"]
            np.testing.assert_array_equal(tally["active"][0], tally["lockedfree"][0])
            np.testing.assert_array_equal(pred["protected"], pred["lockedfree"])
            assert not diff[:, :, ~keep].any()
            actual = tally["lockedfree"][3]
            for j, t in ((0, "frozen"), (3, "protected")):
                expected = np.where(
                    actual[:, None],
                    traces[1][j][0].reshape(-1, 2)[pair],
                    traces[0][j][0].reshape(-1, 2)[pair],
                )
                np.testing.assert_array_equal(expected, pred[t].reshape(-1, 2)[pair])
            zero = store["post"] <= 1e-12
            stats = [
                len(ids),
                count(diff[0, 0]),
                count(diff[0, 1]),
                count(diff[3, 0]),
                count(diff[3, 1]),
                count(~diff.any((0, 1))),
                count(~keep),
                count(zero),
                count(zero & diff[3, 0]),
                count(zero & diff[0, 0]),
                accuracy(store["u"]),
            ]
            for key in keys:
                u, nobs, req, _ = tally[key]
                np.testing.assert_array_equal(mask, req)
                stats.extend([nobs, accuracy(u)])
            info["offer"] = stats

        kw.update(controls=tuple(keys[:2]), after=after)
        return compare(*args, **kw)

    with (
        patch.object(core.gate, "observe", watch),
        patch.object(agent, "compare", prepare),
    ):
        return router.trial(s, k, trained, rate, model, n)


def study(seeds):
    return [router.net.batch(s, trial, router.train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
