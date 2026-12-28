"""Fixed interventions in homogeneous, split and independent cohorts."""

import json

import numpy as np
import rtm_repair_memodaydory_meadowplover as a
import torch
from rtm_repair_memodaydory_nightbuntingfinch import score

g, t, c, m, z, core = a.g, a.t, a.c, a.m, a.z, a.core
SEEDS = range(127901001, 127901005)
RATES = (0.055, 0.115, 0.195, 0.275)
MODES = ("common", "independent", "local", "unrelated", "mean", "solo", "uniform")


def train(system, D, rng, rate):
    par, seq = c.a.world.train(system, D, rng, rate, True)
    net, k = system[3], system[5]
    obs = np.vstack([o for _, _, blocks in seq for _, o, _, _ in blocks])
    x, _ = g.l.extended(rng, obs, 8)
    rows = t.representation(system[0], system[1], x)[2].reshape(-1, 16, 8).mean(1)
    edges = np.cumsum([len(v[2]) for v in seq])
    cut = edges[17]
    center = rows[:cut].mean(0)
    scale = rows[:cut].std(0).clip(min=1.0e-7)
    par.update(center=center.tolist(), unit=scale.tolist())
    best = -np.inf
    for threshold in (0.0, 0.12, 0.6):
        pairs = []
        for old, _, blocks in seq:
            state = c.start(t.posterior(old, par))
            for _, cue, event, like in blocks:
                gain = a.gain(state, g.evidence(net, k, event, cue), like, par)
                pairs.append((state[3], gain))
                state, _ = c.step(state, like, gain, par["eps"], threshold)
        acc, target = map(np.array, zip(*pairs, strict=True))
        for alpha in (1.0, 4.0):
            feat = (rows - center) / scale
            feat[:, :3] += alpha * acc
            design = np.column_stack((np.ones(len(feat)), feat))
            x0 = design[:cut]
            coef = np.linalg.solve(
                x0.T @ x0 + np.diag([0.0] + [8.0] * 8), x0.T @ target[:cut]
            )
            values = np.column_stack((np.zeros(len(feat)), design @ coef)).round(11)
            choice = values.argmax(1)
            logged = np.column_stack((np.zeros(len(feat)), target))
            value = logged[np.arange(cut, len(feat)), choice[cut:]].sum()
            if value > best:
                best = value
                par.update(reset=threshold, alpha=alpha, coef=coef.tolist())
    return par


def modes(rng, source, kind):
    if kind == 0:
        return np.full(16, source)
    if kind == 1:
        return rng.permutation([source] * 8 + [23 + (source - 23 + 5) % 12] * 8)
    return rng.integers(23, 35, size=16)


def solo(ctx, y, par):
    _, u = c.read(ctx, par, y, "external")
    x = (u.reshape(len(y), 8) - par["center"]) / par["unit"]
    logit = np.column_stack(
        (np.zeros(len(x)), np.column_stack((np.ones(len(x)), x)) @ par["coef"])
    )
    return core.norm(np.exp(logit - logit.max(1, keepdims=True))) @ a.tile(ctx)


def references(ctx, par, first, other, y, s, q):
    p, written = a.prior(ctx, y, par, slot=(s, q))
    L = a.likelihood(first, par)
    alone = solo(ctx, y, par)
    mean = a.prior(ctx, y, par, "mean")[0]
    old = a.prev.weights(ctx, par, first, written, "external")[0] @ a.tile(ctx)
    return (
        a.shared(p, L),
        old,
        np.broadcast_to(p, L.shape),
        a.shared(p, a.likelihood(other, par)),
        a.shared(mean, L),
        alone,
        np.broadcast_to(t.UNIFORM, L.shape),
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
            _, _, y, _, s, q = t.representation(sys[0], sys[1], x)
            ps = references(ctx, par, first, other, y, s, q)
            ix = rand.permutation(len(y))
            refs = references(ctx, par, first[ix], other[ix], y[ix], s[ix], q[ix])
            y0 = t.representation(sys[0], sys[1], x[:1])[2]
            own = a.prior(ctx, y0, par)[0]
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
    return [condition(sys, par, seed, rate, kind) for kind in (0, 1, 2)]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
