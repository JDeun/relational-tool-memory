"""Cross independently named requests and readers on a common history."""

import json

import numpy as np
import rtm_repair_memodaydory_fenchough as engine
import rtm_repair_memodaydory_russetcliffkite as run
import torch
from rtm_repair_memodaydory_fenchough import (
    View,
    core,
    g,
    layer3,
    world,
    z,
)
from rtm_repair_memodaydory_goldenbirchchat import screen

base = run.base
SEEDS = range(148901001, 148901005)
RATES = (0.075, 0.125, 0.195, 0.265)


def paths():
    return [(23 + i, 23 + (i + 6) % 12, 23 + (i + 11) % 12) for i in range(12)]


def draw(rng, sr, wires, path, rate, shared):
    u, v, w = path
    past, notes = base.layer.history(rng, wires, u, rate)
    blocks = []
    for mode in (u, v, w, u):
        dev, obs = base.layer.data.draw(rng, wires, mode, rate)
        event = g.start(rng, dev)
        event = event._replace(
            due=event.due * rng.choice([0.445, 0.725, 0.925], len(event.i))
        )
        x, y = g.l.extended(rng, obs, 8)
        if not blocks:
            prefix = x[:1, :7].clone()
        if shared:
            x[:, :7] = prefix
        future = engine.b.vec(rng.uniform(-1, 1, (len(x), 8, 8)))
        blocks.append((dev, obs, event, x, y, future, base.world.ranks(sr)))
    return past, notes, blocks


def compare(asks, reads, apply, group):
    result = {
        (a, b): apply(reads[b], asks[a])
        for a in ("past", "peers")
        for b in ("past", "peers")
    }
    equal = asks["past"] == asks["peers"]
    assert equal[group == 0].all()
    for name in reads:
        np.testing.assert_array_equal(
            result["past", name][equal], result["peers", name][equal]
        )
        np.testing.assert_array_equal(
            result[name, "past"][group == 0], result[name, "peers"][group == 0]
        )
    correct = {k: v.all(-1) for k, v in result.items()}
    out = []
    for zone in range(4):
        use = group == zone
        hh = correct["past", "past"][use]
        hp = correct["past", "peers"][use]
        ph = correct["peers", "past"][use]
        pp = correct["peers", "peers"][use]
        fixes = (pp & ~hh).sum()
        lost = (hh & ~pp).sum()
        diff = fixes - lost
        ag = ph.sum() - hh.sum()
        rg = hp.sum() - hh.sum()
        cross = pp.sum() - ph.sum() - hp.sum() + hh.sum()
        assert ag + rg + cross == diff
        out.append(
            list(
                map(
                    int,
                    [use.sum(), (~equal & use).sum(), fixes, lost, ag, rg, diff, cross],
                )
            )
        )
    return out


def probe(view, par, past, notes, blocks):
    net, rho, k = view.system[3:6]
    ctx = run.restart(layer3.posterior(g.evidence(net, k, past, notes), par), par)
    out = []
    for i, (dev, obs, event, _, _, _, rank) in enumerate(blocks):
        x = world.likelihood(g.evidence(net, k, event, obs), par)
        values = run.data(world.slots(ctx), run.decode(ctx[3]), x)
        pre = core.prepare(view.pre, event)
        rule = par["source"]
        rows = {
            "past": run.dissonance(values, x, rule)[0],
            "peers": run.peers(values, x, rule)[0],
            "baseline": run.peers(values, x, [0] * 4)[0],
        }
        tables = {
            key: run.live.predict(p, rho, obs, par, True) for key, p in rows.items()
        }
        req = {
            key: run.request(core.Channel(view.pre, pre, t), dev, event, rank)
            for key, t in tables.items()
        }
        todo = {q.tobytes(): q for q in req.values()}
        records = {key: z.execute(dev, event, q) for key, q in todo.items()}
        truth, side, seen = g.c.query(dev, dev.task)

        def check(
            t, q, pre=pre, records=records, dev=dev, side=side, seen=seen, truth=truth
        ):
            val = core.Channel(view.pre, pre, t).update(records[q.tobytes()]).round(12)
            return g.c.infer(g.c.take(val, dev.task), side, seen) == truth

        p = values[1]
        mu = x.mean(1)
        j = np.arange(len(x) - 1)
        j = j + (j >= np.arange(len(x))[:, None])
        a = (mu / (mu + x @ p))[j]
        b = run.peer_rates(x / mu[:, None], np.arange(len(x)), j)
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        length = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        corr = np.divide(
            (a * b).sum(1), length, out=np.zeros(len(x)), where=length > 1.0e-14
        )
        group = np.where(
            np.asarray(rule)[values[2]] == 0,
            0,
            1 + (corr > 0.0).astype(int) + (corr > 0.5),
        )
        out.append(
            {
                "calls": len(records),
                "cells": compare(
                    {s: req[s] for s in ("past", "peers")},
                    {s: tables[s] for s in ("past", "peers")},
                    check,
                    group,
                ),
            }
        )
        ctx = run.advance(
            "external",
            ctx,
            None,
            g.evidence(net, k, records[req["baseline"].tobytes()], obs),
            par,
            None,
            i,
        )
    return out


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = world.live.prepare(seed, rng)
    sr = np.random.default_rng(seed + 10000)
    par = run.train(system, D, seed, rate)
    rows = []
    for j, path in enumerate(paths()):
        args = draw(rng, sr, system[-1], path, rate, j % 2 == 0)
        rows.append(probe(View(system, "memory_keep", True), par, *args))
    return dict(
        rows=rows,
        calibration=par["calibration"],
        switch=par["switch"],
        answer=par["answer"],
        acquire=par["acquire"],
        cross=par["cross"],
        all_readers=par["all_readers"],
        robust=par["robust"],
        safe=screen(par["switch"]),
        paired_request=par["paired_request"],
        paired_read=par["paired_read"],
        bounds=par["bounds"],
        cv_request=par["cv_request"],
        cv_read=par["cv_read"],
        held=par["held"],
        held_floor=par["held_floor"],
        power=par["power"],
        power_floor=par["power_floor"],
        **{
            k: par[k]
            for k in [
                "source",
                "source_hits_floor",
                "source_floor",
                "hit_source",
                "hit_power",
                "brier_floor",
                "limited",
                "limited_floor",
                "hit_limited",
                "limited_hits_floor",
                "flat",
                "flat_floor",
                "former",
                "guarded",
                "former_floor",
                "center",
                "center_floor",
                "geo",
                "geo_floor",
                "use_forward",
                "direction_floor",
            ]
        },
    )


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
