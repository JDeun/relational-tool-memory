"""Require positive recent evidence for using the long memory. Reverse tied priorities."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_mossywren as m
import torch

d, cell, g, law, b, z, layer, live = m.d, m.cell, m.g, m.law, m.b, m.z, m.layer, m.live
world, model, layer3, core = m.world, m.model, m.layer3, m.core
build, update, advance = m.build, m.update, m.advance
ARMS = (
    "memory",
    "external",
    "table",
    "full",
    "raw",
    "adapter",
    "ungated",
    "no_long",
    "forget",
    "remove",
    "reverse",
    "output",
)
SEEDS = range(125701001, 125701005)
RATES = (0.055, 0.125, 0.205, 0.285)


def confirm(ctx, params, valid):
    if valid:
        return ctx
    trace = ctx[2].copy()
    trace[0] = -1.0 - params["route"][1]
    return ctx[0], ctx[1], trace


def select(reverse, event, score):
    if not reverse:
        return b.t.choose(event, score)
    allowed = np.arange(8)[None, :] // 2 != event.i[:, None] // 2
    out = np.where(allowed, score.round(12), -np.inf)
    return 7 - out[:, ::-1].argmax(1)


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    net, _rho, k = system[3:6]
    dev, obs, event, x, adapt, row, vec, s, q = tokens
    _, pre = reader
    inputs = model.cue(vec, x, params)
    assert np.array_equal(inputs, obs)
    view = core.prepare(pre, event)
    first = g.evidence(net, k, event, obs)
    records, out, actlog = {}, {}, {}
    err = 0.0
    for name in arms:
        current = st[name]
        ctx, valid = current if isinstance(current[0], tuple) else (current, False)
        used = (
            ctx
            if name in ("raw", "adapter", "ungated", "no_long", "remove")
            else confirm(ctx, params, valid)
        )
        if name == "forget":
            used = confirm((ctx[0], ctx[1], np.zeros(2)), params, False)
        cue = (
            adapt if name == "adapter" else obs if name in ("table", "raw") else inputs
        )
        tab, bank = build(
            "external" if name == "forget" else name,
            system,
            params,
            pre,
            view,
            used,
            cue,
            first,
            row,
            s,
            q,
        )
        if name == "output":
            j = event.j
        elif name == "full":
            post = cell.direct(cell.posterior(net, event), tab)
            j = select(fixed, event, cell.score(net, post, dev, event))
        else:
            j = select(fixed, event, bank.score(dev.task, event))
        actlog[name] = j
        sig = j.tobytes()
        if sig not in records:
            rec = z.execute(dev, event, j)
            records[sig] = rec, g.evidence(net, k, rec, obs)
        rec, like = records[sig]
        if name == "memory":
            miss = rec.z == 0
        if name == "full":
            val = cell.answer(net, cell.direct(cell.posterior(net, rec), tab))
        else:
            val = update(name, bank, rec)
        out[name] = val.round(12)
        if name in ("external", "full", "table"):
            assert np.array_equal(j, actlog["memory"])
            err = max(err, float(abs(out[name] - out["memory"]).max()))
            assert np.array_equal(out[name] >= 0, out["memory"] >= 0)
        allow = False
        if name not in ("raw", "adapter"):
            eps = params["eps"]
            a = eps + 16 * (1 - eps) * (first @ ctx[0])
            d0 = eps + 16 * (1 - eps) * (like @ ctx[0])
            allow = bool((np.log(d0) - np.log(a)).sum() > 1.0e-10)
        st[name] = (advance(name, ctx, first, like, params), allow)
    assert err < 1.0e-10
    return (*d.e.grade(dev, out, actlog, primary, err), miss)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    with torch.no_grad():
        params = layer3.train(system, D, rng, rate)
        reader = (D, core.setup(system[3]))
        run = partial(block, reader=reader)
        cuts = rng.permutation([2, 7, 10, 15] * 3)
        picked = []
        same = []
        for (u, v, w), cut in zip(world.paths(True), cuts, strict=True):
            other = copy.deepcopy(rng)
            picked.append(
                m.assess(
                    system,
                    rng,
                    u,
                    v,
                    w,
                    cut,
                    params,
                    rate,
                    False,
                    arms=ARMS,
                    executor=run,
                )
            )
            same.append(
                m.assess(
                    system,
                    other,
                    u,
                    v,
                    w,
                    cut,
                    params,
                    rate,
                    True,
                    arms=ARMS,
                    executor=run,
                )
            )
            assert rng.bit_generator.state == other.bit_generator.state
        return (picked, params), (same, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    a, b = zip(*(trial(s, r) for s, r in zip(seeds, RATES, strict=True)), strict=True)
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
