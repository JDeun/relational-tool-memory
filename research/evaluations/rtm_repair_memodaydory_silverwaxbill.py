"""Fixed interventions in homogeneous, split and independent cohorts."""

import json

import numpy as np
import rtm_repair_memodaydory_copperdove as a
import torch
from rtm_repair_memodaydory_nightbuntingfinch import score

g, t, c, m, z, core = a.g, a.t, a.c, a.m, a.z, a.core
SEEDS = range(129101001, 129101005)
RATES = (0.045, 0.105, 0.19, 0.27)
MODES = (
    "mix",
    "none",
    "half",
    "all",
    "unrelated",
    "solo",
    "flat",
    "uniform",
    "forget",
    "constant",
)


def logits(trace, par, mode="mix"):
    if mode == "forget":
        trace = np.zeros(3)
    if mode == "weak":
        trace = trace * 0.25
    if mode == "swap":
        trace = trace[[1, 0, 2]]
    if mode == "negative":
        trace = -trace
    x = (trace - par["loc"]) / par["sd"]
    return np.r_[0.0, np.r_[1.0, x] @ np.asarray(par["ridge"])] * par["beta"]


def soft(row):
    v = np.exp(row - row.max())
    return v / v.sum()


def prior(ctx, par, mode="mix", trace=None):
    v = logits(ctx[3] if trace is None else trace, par, mode)
    return soft(v) @ a.base.tile(ctx)


def train(system, D, rng, rate):
    par, seq = c.a.world.train(system, D, rng, rate, True)
    net, k = system[3], system[5]
    samples = []
    for i, (old, _, blocks) in enumerate(seq):
        state = c.start(t.posterior(old, par))
        for _, cue, event, like in blocks:
            first = g.evidence(net, k, event, cue)
            g0 = a.gain(state, first, like, par)
            samples.append(
                (i, state, g0, a.likelihood(first, par), a.likelihood(like, par))
            )
            state, _ = c.step(state, like, g0, par["eps"], np.inf)
    t0, target = map(
        np.array,
        zip(*[(s[3], inc) for i, s, inc, _, _ in samples if i < 18], strict=True),
    )
    loc = t0.mean(0)
    sd = t0.std(0).clip(min=1.0e-6)
    design = np.column_stack((np.ones(len(t0)), (t0 - loc) / sd))
    coef = np.linalg.solve(
        design.T @ design + np.diag([0.0, 8.0, 8.0, 8.0]), design.T @ target
    )
    par.update(loc=loc.tolist(), sd=sd.tolist(), ridge=coef.tolist(), reset=0.12)
    values = []
    for beta in (1.0, 4.0, 16.0, 64.0):
        par.update(beta=beta)
        val = 0.0
        for i, state, _, L, B in samples:
            if i < 18:
                continue
            p = prior(state, par)
            val += np.log(a.joint(p, B) / a.joint(p, L))
        values.append((val, -beta))
    par.update(beta=-max(values)[1])
    return par


def modes(rng, source, kind):
    if kind == 0:
        return np.full(16, source)
    if kind == 1:
        return np.where(rng.random(16) < 0.5, source, rng.integers(23, 35, size=16))
    if kind == 2:
        return rng.permutation([source] * 8 + [23 + (source - 23 + 7) % 12] * 8)
    return rng.integers(23, 35, size=16)


def references(ctx, par, first, other):
    p = prior(ctx, par)
    L = a.likelihood(first, par)
    solo = np.broadcast_to(p, L.shape)
    return (
        a.mixed(p, L),
        a.mixed(p, L, a.A[:1]),
        a.mixed(p, L, a.A[1:2]),
        a.mixed(p, L, a.A[-1:]),
        a.mixed(p, a.likelihood(other, par)),
        solo,
        a.mixed(c.EMPTY, L),
        np.broadcast_to(t.UNIFORM, L.shape),
        a.mixed(prior(ctx, par, "forget"), L),
        a.mixed(a.base.tile(ctx).mean(0), L),
    )


def condition(sys, par, seed, rate, kind):
    net, rho, k, wires = sys[3:]
    pre = core.setup(net)
    rng = np.random.default_rng(seed + 40000)
    rand = np.random.default_rng(seed + 20000)
    ghost = np.random.default_rng(seed + 10000)
    out = []
    for u, v, w in a.paths():
        old, notes = m.layer.history(rng, wires, u, rate)
        ctx = c.start(t.posterior(g.evidence(net, k, old, notes), par))
        vals = np.zeros((len(MODES), 5), int)
        gains = np.zeros(len(MODES))
        errors = np.zeros(3)
        for source in (u, v, w, u):
            dev, obs = m.layer.data.draw(rng, wires, modes(rand, source, kind), rate)
            ev = a.pressure(g.start(rng, dev), rng)
            ghost_dev, bits = m.layer.data.draw(
                ghost, wires, ghost.integers(23, 35, size=16), rate
            )
            other = g.evidence(net, k, g.start(ghost, ghost_dev), bits)
            first = g.evidence(net, k, ev, obs)
            x, _ = g.l.extended(rng, obs, 8)
            _, _, y, _, _s, _q = t.representation(sys[0], sys[1], x)
            ps = references(ctx, par, first, other)
            assert abs(ps[1] - ps[5]).max() < 1.0e-10
            ix = rand.permutation(len(y))
            refs = references(ctx, par, first[ix], other[ix])
            y0 = t.representation(sys[0], sys[1], x[:1])[2]
            own = references(ctx, par, first[:1], other[:1])[0][0]
            errors = np.maximum(
                errors,
                [
                    abs(np.stack(ps)[:, ix] - np.stack(refs)).max(),
                    abs(own - ps[5][0]).max(),
                    abs(y0 - y[:1]).max(),
                ],
            )
            view = core.prepare(pre, ev)
            banks = [
                core.Channel(pre, view, a.live.predict(p, rho, obs, par, True))
                for p in ps
            ]
            rec = z.execute(dev, ev, ev.j)
            last = g.evidence(net, k, rec, obs)
            L, B = a.likelihood(first, par), a.likelihood(last, par)
            for j, (p, bank) in enumerate(zip(ps, banks, strict=True)):
                hits, ok = score(dev, bank.update(rec))
                if not j:
                    base = ok
                vals[j, :3] += hits
                vals[j, 3:] += [int((base & ~ok).sum()), int((~base & ok).sum())]
                gains[j] += np.log((p * B).sum(1) / (p * L).sum(1)).sum()
            ctx = a.advance(ctx, first, last, par)
        assert max(errors) < 1.0e-10, errors
        out.append(
            {"counts": vals.tolist(), "logs": gains.tolist(), "error": errors.tolist()}
        )
    return out


def trial(seed, rate):
    sys, D = a.live.prepare(seed, np.random.default_rng(seed))
    par = train(sys, D, np.random.default_rng(seed + 30000), rate)
    return [condition(sys, par, seed, rate, kind) for kind in (0, 1, 2, 3)]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
