"""Paired interventions at one transition and closed-loop tie policies."""

import json

import numpy as np
import rtm_repair_memodaydory_pineknot as a
import torch
from rtm_repair_memodaydory_nightbuntingfinch import score

SEEDS = range(126501001, 126501005)
RATES = (0.06, 0.14, 0.22, 0.30)
MODES = ("rank", "high", "once", "low", "index")
core, g, t, z = a.core, a.g, a.t, a.z


def restrict(pre, view, ev, score, rank, ctx, rho, obs, par, sign=1):
    mask = a.tied(ev, score)
    j = a.best(mask, rank)
    ix = np.flatnonzero(mask.sum(1) > 1)
    if len(ix):
        p = a.forecast(
            pre, (view[0][ix], view[1][ix]), a.legs(ctx, rho, obs[ix], par), ev.due[ix]
        )
        j[ix] = a.choose(mask[ix], rank[ix], sign * a.js(p))[0]
    return j


def step(sys, par, pre, ctx, block, rank, mode):
    net, rho, k = sys[3:6]
    dev, obs, ev = block[:3]
    view = core.prepare(pre, ev)
    tab, idx, _ = t.plan(ctx, par, rho, obs, "external")
    bank = core.Channel(pre, view, tab)
    points = bank.score(dev.task, ev)
    mask = a.tied(ev, points)
    j = a.best(mask, rank)
    if mode == "index":
        j = mask.argmax(1)
    sign = 1 if mode == "high" else -1
    if mode in ("high", "low"):
        j = restrict(pre, view, ev, points, rank, ctx, rho, obs, par, sign)
    full = a.expand(net, ev, a.legs(ctx, rho, obs, par))
    info = a.kl(full)
    if mode in ("high", "low"):
        assert np.array_equal(j, a.choose(mask, rank, sign * info)[0])
    first = g.evidence(net, k, ev, obs)
    rec = z.execute(dev, ev, j)
    complete = g.evidence(net, k, rec, obs)
    hits, ok = score(dev, bank.update(rec))
    rate = par["route"][3]
    gain = t.gained(
        t.ratios(first, ctx[:2], par), t.ratios(complete, ctx[:2], par), rate
    )
    return (
        t.finish(ctx, first, complete, par),
        j,
        ok,
        [
            *hits.tolist(),
            int((rec.z == 0).sum()),
            idx,
            float(np.r_[0.0, gain][idx]),
            float(info[np.arange(len(j)), j].sum()),
        ],
    )


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sr = np.random.default_rng(seed + 10000)
    sys, D = a.live.prepare(seed, rng)
    net, _, k, wires = sys[3:]
    par = t.train(sys, D, np.random.default_rng(seed + 30000), rate)
    pre = core.setup(net)
    out = []
    for path in a.paths():
        past, notes, blocks = a.draw(rng, wires, path, rate, False)
        start = t.init(g.evidence(net, k, past, notes), par)
        states = {n: start for n in MODES}
        rows = []
        for i, block in enumerate(blocks):
            rank = a.ranks(sr)
            row = {}
            for n in MODES:
                mode = ("high" if i == 1 else "rank") if n == "once" else n
                states[n], j, ok, res = step(
                    sys, par, pre, states[n], block, rank, mode
                )
                if n == "rank":
                    ref, base = j, ok
                row[n] = res + [
                    int((ref != j).sum()),
                    int((ok & ~base).sum()),
                    int((~ok & base).sum()),
                ]
            if i == 0:
                assert row["once"] == row["rank"]
            rows.append(row)
        out.append(rows)
    return out


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
