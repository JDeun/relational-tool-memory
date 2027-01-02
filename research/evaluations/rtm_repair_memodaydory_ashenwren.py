"""Choose the inspection with smallest worst opportunity loss across two priors."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_rainparrot as basecase
import torch

world, layer3, model, core, e = (
    basecase.world,
    basecase.layer3,
    basecase.model,
    basecase.core,
    basecase.e,
)
d, cell, g, law, b, z, layer, live = e.d, e.cell, e.g, e.law, e.b, e.z, e.layer, e.live
plan, step, update = basecase.plan, basecase.step, basecase.update
SEEDS = range(124101001, 124101005)
RATES = (0.07, 0.15, 0.20, 0.29)
ARMS = (
    "memory",
    "external",
    "full",
    "threshold",
    "raw",
    "adapter",
    "both",
    "erase",
    "remove",
    "reverse",
    "output",
)


def robust(event, a, b0):
    allow = np.arange(8)[None, :] // 2 != event.i[:, None] // 2

    def diff(v):
        valid = np.where(allow, v, -np.inf)
        return valid - valid.max(1, keepdims=True)

    return np.minimum(diff(a), diff(b0))


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    _, _, _, net, _rho, k, _ = system
    dev, obs, event, x, adapt, row, vec, s, q = tokens
    _D, pre = reader
    inputs = model.cue(vec, x, params)
    assert np.array_equal(inputs, obs)
    view = core.prepare(pre, event)
    first = g.evidence(net, k, event, obs)
    prior, records, out, actlog, nexts = {}, {}, {}, {}, {}
    err = 0.0
    for name in arms:
        ctx, trace = st[name]
        i = id(ctx)
        if i not in prior:
            prior[i] = law.advance(ctx, first, params)
        p, h, _, a = prior[i]
        cue = adapt if name == "adapter" else obs if name == "raw" else inputs
        f = cue, row, s, q
        action, answer, state, tab = plan(
            name, system, params, pre, view, p, h, a, trace, f
        )
        if fixed or name == "output":
            j = event.j
        elif name in ("memory", "external", "full", "erase", "reverse"):
            null = np.full_like(answer, 1 / 16)
            if name == "full":
                unweighted = cell.posterior(net, event)
                scores = [
                    cell.score(net, cell.direct(unweighted, t), dev, event)
                    for t in (answer, null)
                ]
            else:
                if state is not None:
                    state.install(answer)
                scores = [
                    step(pre, view, answer, state).score(dev.task, event),
                    step(pre, view, null, None).score(dev.task, event),
                ]
            j = b.t.choose(event, robust(event, *scores))
        else:
            j = b.t.choose(event, step(pre, view, action, state).score(dev.task, event))
        actlog[name] = j
        sig = j.tobytes()
        probs = None if tab is None else world.forecast(pre, view, tab, event, j)
        if sig not in records:
            rec = z.execute(dev, event, j)
            records[sig] = rec, g.evidence(net, k, rec, obs)
        rec, like = records[sig]
        if name == "memory":
            miss = rec.z == 0
        if name == "full":
            val = cell.answer(net, cell.direct(cell.posterior(net, rec), answer))
        else:
            val = update(pre, view, answer, state, rec)
        out[name] = val.round(12)
        if name in ("external", "full"):
            assert np.array_equal(j, actlog["memory"])
            err = max(err, float(abs(out[name] - out["memory"]).max()))
            assert np.array_equal(out[name] >= 0, out["memory"] >= 0)
        if (i, sig) not in nexts:
            nexts[i, sig] = law.advance(ctx, like, params)[2]
        st[name] = (
            nexts[i, sig],
            trace if probs is None else layer3.carry(trace, probs, rec),
        )
    assert err < 1.0e-10
    return (*d.e.grade(dev, out, actlog, primary, err), miss)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    with torch.no_grad():
        params = layer3.train(system, D, rng, rate)
        reader = (D, core.setup(system[3]))
        run = partial(block, reader=reader)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        picked = []
        same = []
        for (u, v, w), cut in zip(world.paths(True), cuts, strict=True):
            other = copy.deepcopy(rng)
            picked.append(
                basecase.assess(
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
                basecase.assess(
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
