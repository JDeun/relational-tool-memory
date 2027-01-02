"""Test autonomous tool choices after learning paired answer probabilities."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_meadowridgekite import Trust, own
from rtm_repair_memodaydory_snowybrookjay import (
    TAGS,
    Filter,
    Gate,
    a,
    classify,
    d,
    damage,
    grade,
    h,
    learn,
    live,
    m,
    q,
    read,
    restore,
    transfer,
    variant,
    x,
)

SEEDS = range(299101001, 299101009)
RUN = (
    *TAGS,
    "zero",
    "fixed",
    "ablated",
    "negative",
    "once",
    "six",
    "discard",
    "smooth",
)


def policy(events, archive, flag, coef, tag, models):
    state = Trust(archive, coef, "smooth", verify=False)
    if tag == "prior":
        state.p = float(torch.from_numpy(models["prior"][0]).sigmoid().item())
    entries = []
    for event in events:
        g = state.prior()
        pre = q.tools.prepare(event, x.law(flag), g.sum(0))
        masks = q.bits(event)
        p = x.forecast(g, masks, pre[2], pre[4])
        idx = x.select(p)
        row, known = q.tools.observe(event, pre, idx)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[idx]
        ans, snap = state.update(row, mask, pack)
        ref = own.answer(p, idx, row[7][1])
        state.err = max(state.err, float(abs(ans - ref).max()))
        assert state.err < 1e-10 and q.rank(ans) == q.rank(ref)
        entries.append((row, mask, pack, {"memory": ans, "direct": ref}, snap))
    return entries, state


def neural(events, archive, flag, models, tag, coef):
    agent = Gate(archive, coef, models, tag)
    law = x.law(flag)
    entries = []
    nll = []
    for event in events:
        g = agent.prior.reshape(2, 10, 2)
        pre = q.tools.prepare(event, law, g.sum(0))
        masks = q.bits(event)
        p = x.forecast(g, masks, pre[2], pre[4])
        idx = x.select(p)
        if tag == "memory":
            alt = x.forecast(agent.direct.reshape(2, 10, 2), masks, pre[2], pre[4])
            agent.err = max(agent.err, float(abs(p - alt).max()))
            assert idx == x.select(alt) and agent.err < 1e-10
        row, known = q.tools.observe(event, pre, idx)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[idx]
        nll.append(-np.log((g * d.like(row, mask)).sum()))
        ans, snap = agent.predict(row, mask, pack)
        if tag != "memory":
            ans = {"memory": ans[tag]}
        entries.append((row, mask, pack, ans, snap))
    return entries, agent.err, float(np.mean(nll))


def run(seed, k, kind, interrupt, coef, flips, models):
    paths = {}
    errors = []
    for tag in RUN:
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = transfer(events, k % 2, flips)
        if tag in ("once", "six", "discard"):
            e, err = live(
                events, archive, k % 2, coef, "memory" if tag == "six" else tag
            )
        elif tag in ("smooth", "prior"):
            e, agent = policy(events, archive, k % 2, coef, tag, models)
            err = agent.err
        else:
            e, err, cost = neural(events, archive, k % 2, models, tag, coef)
            if tag == "memory":
                loss = cost
        paths[tag] = (archive, logs, e)
        errors.append(err)
    archive, _, main = paths["memory"]
    plain = Filter(archive, coef, "once", verify=False)
    fixed = Gate(archive, coef, models, "fixed")
    now = Gate(archive, coef, models, "local")
    single = Gate(archive, coef, models, "readout")
    costs = []
    for row, mask, pack, pred, _ in main:
        l = d.like(row, mask)
        costs.append(-np.log((l * fixed.prior).sum()))
        pred["shared_once"] = read(plain.advance([l], row[6]), mask, pack)
        pred["shared_fixed"] = fixed.predict(row, mask, pack)[0]["fixed"]
        pred["shared_local"] = now.predict(row, mask, pack)[0]["local"]
        pred["shared_readout"] = single.predict(row, mask, pack)[0]["readout"]
    assert tuple(main[0][3])[:2] == ("memory", "direct")
    out = grade(paths)
    changes = restore(archive, main, models, flips, [v[-1] for v in main], coef)
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(errors),
        revised=changes,
        nll=[loss, float(np.mean(costs))],
    )
    return out


def batch(first, i, coef, models):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            damage(first + i, k, variant(first, k, i)),
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    fit = m.fit(seeds[0] + 50000)
    models, stats = learn(seeds[0] + 60000, fit[1])
    reports = [batch(seeds[0], i, fit[1], models) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
        "stats": stats,
        "models": {k: [v.tolist() for v in vs] for k, vs in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
