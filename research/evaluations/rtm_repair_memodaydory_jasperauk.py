"""Retain a single bank of shared reliability coordinates across real observations."""

import json

import numpy as np
import rtm_repair_memodaydory_frostibis as world
import rtm_repair_memodaydory_rubypewee as old
import torch
from rtm_repair_memodaydory_rubypewee import c, core, fit, g, layer3, live, z

SEEDS = range(130501001, 130501005)
RATES = (0.045, 0.125, 0.215, 0.295)


class Recurrent(c.m.basecase.State):
    def __init__(self, pre, view, trace):
        self.pre = pre
        self.mass, self.q = view
        self.s = np.zeros((len(self.q), 4, 3, 2))
        self.s[0, :3, 0, 0] = trace
        self.done = False
        self.sent = False

    @property
    def trace(self):
        return self.s[0, :3, 0, 0]

    def update(self, rec):
        if self.done or np.any(rec.z == g.c.CANCEL):
            raise ValueError("missing or repeated observation")
        h = self.q * core.likelihood(self.pre, rec.j, rec.z, rec.due[:, None, None])
        mass = h.sum(1)
        if np.any(mass <= 0):
            raise ValueError("empty response")
        self.write(core.norm(self.read() * mass))
        self.s[:, :, 0, 1] = self.pre[3] * (
            (self.read() * (2 * (h[:, 0] + h[:, 2]) / mass - 1)) @ core.S
        )
        self.done = True
        return self.answer()

    def answer(self):
        if not self.done:
            raise ValueError("no response")
        x = self.s[:, :, 0, 1]
        y = self.pre[3] * (self.read() @ core.S)
        return np.stack((x, y, -y), -1).reshape(-1, 12)

    def carry(self, inc, policy):
        if not self.done or self.sent:
            raise ValueError("expected one fresh transition")
        self.trace[:] = policy(self.trace, inc)
        self.sent = True
        return self.trace.copy()


def decay(trace, inc):
    if inc is None:
        return trace.copy()
    return 0.6 * trace + inc


def begin(ctx, par, pre, view, first, system, cue, mode):
    bank = Recurrent(pre, view, ctx[3]) if mode == "memory" else None
    trace = bank.trace if bank is not None else ctx[3]
    p = fit.prior(ctx, par, mode, trace)
    weights = world.mixed(p, world.likelihood(first, par))
    tab = live.predict(weights, system[4], cue, par, True)
    if bank is None:
        bank = core.Channel(pre, view, tab)
    else:
        bank.install(tab)
    return bank


def commit(ctx, end, eps, trace):
    rec = layer3.law.base.initial(end, eps)
    w = rec * ctx[2]
    return ctx[0], rec, w / w.sum(), trace, 0.0


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sr = np.random.default_rng(seed + 10000)
    sys, D = live.prepare(seed, rng)
    net, _, k, wires = sys[3:]
    par = fit.train(sys, D, np.random.default_rng(seed + 30000), rate)
    pre = core.setup(net)
    rows = []
    for n in (1, 16):
        err = np.zeros(4)
        counts = np.zeros(6, int)
        for path in world.paths():
            history, notes = world.m.layer.history(rng, wires, path[0], rate)
            blocks = []
            for kind in (*path, path[0]):
                device, cues = world.m.layer.data.draw(rng, wires, kind, rate, n)
                item = world.pressure(g.start(rng, device), rng)
                blocks.append((device, cues, item))
            ctx = c.start(layer3.posterior(g.evidence(net, k, history, notes), par))
            for dev, obs, ev in blocks:
                first = g.evidence(net, k, ev, obs)[:n]
                cue = obs[:n]
                job = dev.task[:n]
                view = core.prepare(pre, ev)
                small = tuple(x[:n] for x in view)

                def sub(e, ix):
                    return e._replace(
                        i=e.i[ix], j=e.j[ix], y=e.y[ix], due=e.due[ix], z=e.z[ix]
                    )

                item = sub(ev, slice(n))
                banks = [
                    begin(ctx, par, pre, small, first, sys, cue, name)
                    for name in ("memory", "external")
                ]
                banks.append(
                    old.build(
                        "memory",
                        sys,
                        par,
                        pre,
                        small,
                        ctx,
                        cue,
                        first,
                        None,
                        None,
                        None,
                    )[1]
                )
                idx = np.arange(n)[::-1]
                rev = begin(
                    ctx,
                    par,
                    pre,
                    tuple(x[idx] for x in small),
                    first[idx],
                    sys,
                    cue[idx],
                    "memory",
                )
                vals = np.stack(
                    [b.score(job, item) for b in banks]
                    + [rev.score(job[idx], sub(item, idx))[idx]]
                )
                rank = world.ranks(sr, n)
                choices = np.stack(
                    [
                        world.prev.world.best(world.prev.world.tied(item, v), rank)
                        for v in vals
                    ]
                )
                rec = z.execute(dev, ev, choices[0])
                end = g.evidence(net, k, rec, obs)[:n]
                short = sub(rec, slice(n))
                a, b, prior = banks
                pred = np.stack(
                    [
                        a.update(short),
                        b.update(short),
                        old.update("memory", prior, short),
                        rev.update(sub(short, idx))[idx],
                    ]
                )
                assert np.array_equal(a.trace, ctx[3])
                inc = world.gain(ctx, first, end, par)
                carried = a.carry(inc, decay)
                expected = world.ref.advance(ctx, first, end, par)
                err = np.maximum(
                    err,
                    [
                        abs(vals - vals[0]).max(),
                        abs(pred - pred[0]).max(),
                        abs(a.answer() - pred[0]).max(),
                        abs(carried - expected[3]).max(),
                    ],
                )
                assert np.array_equal(a.answer(), pred[0])
                assert a.s.size == 24 * n and carried.nbytes == 24
                counts += [
                    1,
                    n,
                    int((choices != choices[0]).sum()),
                    int(((pred.round(12) >= 0) != (pred[0].round(12) >= 0)).sum()),
                    int((carried != ctx[3]).any()),
                    int((short.z == 0).sum()),
                ]
                ctx = commit(ctx, end, par["eps"], carried)
        assert max(err) < 1.0e-10 and not counts[2:4].any()
        rows.append({"counts": counts.tolist(), "errors": err.tolist()})
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
