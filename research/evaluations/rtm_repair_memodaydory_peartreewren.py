"""Reassign one prebudgeted observation within each chosen pair."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_maplecreektern as router
import rtm_repair_memodaydory_sunwardwillow as ledger
from rtm_repair_memodaydory_amberstreamfinch import agent, core

SEEDS = range(215301001, 215301005)


def value(u, p, no, yes):
    assert np.max(abs(u - p * yes - (1 - p) * no)) < 2.0e-12
    val = p * abs(yes - 0.5) + (1 - p) * abs(no - 0.5) - abs(u - 0.5)
    assert val.min() >= -2e-12 and np.all(val <= np.minimum(u, 1 - u) + 2e-12)
    return np.maximum(val, 0.0)


def redirect(initial, public, req, u, choices, ids, acts):
    mask = req & (initial != public)
    assert mask[ids].all()
    v = np.stack([value(u, *r) for r in choices])
    prev = v[acts, ids].copy()
    v[:, ~mask] = -np.inf
    rows = (
        v.reshape(len(v), -1, 2).transpose(1, 0, 2).reshape(len(v.T) // 2, -1)[ids // 2]
    )
    opt = np.argmax(np.round(rows, 12), axis=1)
    take = rows[np.arange(len(ids)), opt] > prev + 1e-12
    changed = np.where(take, 2 * (ids // 2) + opt % 2, ids)
    action = np.where(take, opt // 2, acts)
    return changed, action, prev, v[action, changed]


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
            initial, ids, acts, _ = dispatch(
                view, op, wt, table, refs, request, choices
            )
            idx, action, prev, post = redirect(
                initial, public, request, view.u, choices, ids, acts
            )
            assert np.array_equal(idx // 2, ids // 2)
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
            count = lambda v: int(np.sum(v))
            units = lambda v: int(np.rint(v.sum() * 1.0e6))
            store["effect"] = [
                len(ids),
                count(idx != ids),
                count(action != acts),
                count((idx != ids) & (action != acts)),
                count(post <= 1e-12),
                units(prev),
                units(post),
            ]
            if key == "lockedfree":
                return initial, ids, acts, prev
            stay = post > 1e-12 if key == "skipfree" else np.ones_like(ids, bool)
            return initial, idx[stay], action[stay], post[stay]

        with patch.object(core.gate, "dispatch", plan):
            out = original(x, kind, req, v, op, wt, views, *args, **kw)
        tally[key] = (out[0], len(out[3]), req)
        return out

    compare = agent.compare

    def prepare(*args, **kw):
        extra = kw["after"]

        def after(target, groups, pred, data, record, state):
            extra(target, groups, pred, data, record, state)
            info = data["info"]
            info["transitions"] = ledger.changes(target, groups, pred, store["public"])
            stats = store["effect"]
            mask = tally["active"][2]
            count = lambda u: int(np.sum(mask & ((u > 0.5) == groups)))
            stats.append(count(store["u"]))
            for key in keys:
                u, nobs, req = tally[key]
                np.testing.assert_array_equal(mask, req)
                stats.extend([nobs, count(u)])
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
