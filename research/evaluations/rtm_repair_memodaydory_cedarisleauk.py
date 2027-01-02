"""Ask a current instrument only where the response can change joint utility."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_hillbanksnipe as plan
import rtm_repair_memodaydory_pearlwoodswift as rel
import rtm_repair_memodaydory_plainsnowfinch as device
from rtm_repair_memodaydory_hillbanksnipe import a, core, d, g, model, u

SEEDS = range(206501001, 206501005)
BASE = d.job


def fixed(seed, typ, flag, ans, regime):
    # The two potential reports use the same disturbance.
    def reply(idx, bits):
        return ans[idx] ^ ((flag[idx] != bits) & regime[idx].astype(bool))

    return reply


def job(seed, k, n, factory=fixed):
    raw = device.natural
    endpoint = []

    def construct(rng, copy, err=0.2):
        t, f, y = raw(rng, copy, err)
        endpoint.append(factory(seed, t, f, y, copy))
        return t, f, y

    with patch.object(device, "natural", construct):
        world = BASE(seed, k, n)
    (one,) = endpoint
    world._episode.task.port = one
    return world


def prior(x, kind, u0):
    f, y = x.task.flag, x.task.ans
    p = core.posterior(kind.rate, x.typ)
    branches = [core.prob(f, y, kind, np.full_like(p, v)) for v in (0.0, 1.0)]
    assert np.max(abs(branches[0] * (1 - p) + branches[1] * p - u0)) < 1.0e-12
    return [(p, *branches)]


def forecast(v, op, wt, table, refs):
    public = g.public(v)
    keep = np.ones(len(public), bool)
    pure = v._replace(u=np.ones_like(v.u))
    scale = model.e.factors(pure, op, wt)

    def margins(S):
        scores = model.e.expand(pure, scale, S, keep)
        idx = np.arange(len(keep)), public
        p = scores[idx].copy()
        scores[idx] = -1.0
        return p, scores.max(1) - p

    base, diff = margins(table)
    bound = np.minimum.reduce([diff, *(margins(S)[1] for S in refs)])

    def value(u):
        default = 1.0 - u + u * base
        return default + np.where(u * (bound + 1.0) > 1.0, u * (diff + 1.0) - 1.0, 0.0)

    return value


def dispatch(view, op, wt, table, refs, req, prospects, price=0.001):
    pub = g.public(view)
    original = model.e.constrained(view, op, table, refs, wt, False)[0]
    active = req & (pub != original)
    value = forecast(view, op, wt, table, refs)
    base = value(view.u)
    mate = base[np.arange(len(base)) ^ 1]
    gain = np.stack(
        [
            (p * value(yes) + (1.0 - p) * value(no) - base) * mate
            for p, no, yes in prospects
        ]
    )
    gain[:, ~active] = -np.inf
    flat = gain.reshape(len(gain), -1, 2).transpose(1, 0, 2).reshape(len(base) // 2, -1)
    best = flat.argmax(1)
    surplus = flat.max(1) - price
    pair = np.flatnonzero(surplus > 1.0e-12)
    ids = pair * 2 + best[pair] % 2
    return original, ids, best[pair] // 2, surplus[pair]


def flip(x, ids, acts):
    assert not acts.any()
    y = x.task.port(ids, 1 - x.task.flag[ids])
    return y != x.task.ans[ids]


def observe(x, kind, req, v, op, wt, views, policy=prior, call=flip):
    _, _, table, refs = views[0][0]
    choices = policy(x, kind, v.u)
    initial, ids, acts, profit = dispatch(v, op, wt, table, refs, req, choices)
    assert len(ids) == len(np.unique(ids // 2))
    assert np.all(initial[ids] != g.public(v)[ids])
    result = call(x, ids, acts)
    yes, no = [np.stack([arm[j] for arm in choices])[acts, ids] for j in (2, 1)]
    updated, reverse = v.u.copy(), v.u.copy()
    updated[ids] = np.where(result, yes, no)
    reverse[ids] = np.where(result, no, yes)
    same = x.task.flag == x.task.ans
    stat = [
        int(req.sum()),
        int((req & (initial != g.public(v))).sum()),
        len(ids),
        len(ids),
        int(result.sum()),
        0,
        len(ids),
        int(np.rint(profit.sum() * 1e6)),
        int(same[ids].sum()),
    ]
    return updated, {"unchecked": v.u, "opposite": reverse}, stat, ids, acts, result


def run(
    seed,
    k,
    trained,
    n=256,
    factory=fixed,
    policy=prior,
    call=flip,
    chooser=rel.choose,
    tape=None,
):
    saved = {}

    def sensor(x, kind, req, v, op, wt, views):
        update, alt, stat, ids, acts, reply = observe(
            x, kind, req, v, op, wt, views, policy, call
        )
        saved.update(before=v.u, after=update, req=req, ids=ids, acts=acts, reply=reply)
        return update, alt, stat

    paired = plan.calib.paired

    def scored(target, groups, pred, left, right):
        if right == "unchecked":
            mask = saved["req"]
            pre, post = [(saved[name] > 0.5) == groups for name in ("before", "after")]
            val = [int((mask & v).sum()) for v in (pre, post, ~pre & post, pre & ~post)]
            actions = saved["acts"]
            saved["stats"] = val + [int((actions == i).sum()) for i in (0, 1)]
            if tape is not None:
                tape.update(
                    pick=pred[left].copy(),
                    ids=saved["ids"],
                    actions=actions,
                    reply=saved["reply"],
                    request=mask,
                )
        return paired(target, groups, pred, left, right)

    def instrument(s, j, n):
        return job(s, j, n, factory)

    with (
        patch.object(d, "job", instrument),
        patch.object(u, "circuit", rel.circuit),
        patch.object(plan.calib, "paired", scored),
    ):
        out = plan.study_one(seed, k, trained, n, chooser=chooser, experiment=sensor)
    out["info"]["signals"] = saved["stats"]
    return out


def trial(seed, k, trained, n=256):
    return run(seed, k, trained, n)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
