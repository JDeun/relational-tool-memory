"""Replay a corrected device history and continue from the original state."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_clearibis as model
import rtm_repair_memodaydory_pinekestrel as prior
import torch

core, gate, g, b, z, law = model.core, model.gate, model.g, model.b, model.z, model.law
SEEDS = range(122501001, 122501005)


class View:
    def __init__(self, system, arm, reuse):
        self.system = system
        self.mode = arm.split("_")[0]
        self.keep = arm.endswith("_keep")
        self.reuse = reuse
        self.pre = core.setup(system[3])
        self.views = {}
        self.c = np.zeros(3, int)

    def sizes(self):
        if not self.views:
            return [0, 0, 0]
        return np.sum(
            [
                [prior.payload(k), prior.payload((cue, y, signs)), prior.payload(s)]
                for k, (cue, y, signs, s) in self.views.values()
            ],
            0,
        ).tolist()

    def features(self, i, x, par):
        if i in self.views:
            key, value = self.views[i]
            if torch.equal(x, key):
                self.c[1] += 1
                return value
            self.c[2] += 1
        self.c[0] += 1
        base, head, d0 = self.system[:3]
        u, v, row, signs, s = model.representation(base, head, x)
        if self.mode == "raw":
            cue = x[:, -1, :4].sign().numpy()
        elif self.mode == "adapter":
            cue = (u @ d0).sign().numpy()
        else:
            cue = model.cue(v.numpy(), x[:, -1, :4].numpy(), par)
        value = (
            cue,
            row if self.mode in ("memory", "external") else None,
            signs,
            s if self.keep else None,
        )
        if self.reuse:
            self.views[i] = x.clone(), value
        return value


def chain(view, par, past, notes, blocks, fixed=None, audit=False):
    base, head, _, net, rho, k, _ = view.system
    mode = view.mode
    start = now()
    state = law.start(g.evidence(net, k, past, notes), par)
    clocks = [0, now() - start, 0, 0, 0]
    trace = []
    logs = []
    for i, (dev, obs, event, x, y, future) in enumerate(blocks):
        t0 = now()
        p, h, _, r = law.advance(state, g.evidence(net, k, event, obs), par)
        t1 = now()
        cue, row, signs, s = view.features(i, x, par)
        prepared = core.prepare(view.pre, event)
        if mode == "memory":
            memory = model.State(view.pre, prepared, p, h, r, cue, row, rho, par)
            if audit:
                first = memory.s.copy()
        else:
            if mode == "external":
                tab, _ = gate.reveal(
                    p, h, r, cue, row.reshape(len(x), 8), rho, par, "joint"
                )
            elif mode == "raw":
                tab = model.data.task.table(net, k, law.mix(p, h), cue, par)
            else:
                tab = (1 - par["eps"]) * g.fit.t.tree(
                    law.mix(p, h) @ g.P @ k[15].T, cue
                ) + par["eps"] / 16
            memory = core.Channel(view.pre, prepared, tab)
        choice = b.t.choose(event, memory.score(dev.task, event))
        t2 = now()
        rec = z.execute(dev, event, choice) if fixed is None else fixed[i]
        logs.append(rec)
        truth, side, seen = g.c.query(dev, dev.task)
        t3 = now()
        if mode == "memory":
            memory.update(rec)
            val = memory.answer()
        else:
            val = memory.update(rec)
        val = val.round(12)
        pred = g.c.infer(g.c.take(val, dev.task), side, seen)
        t4 = now()
        state = law.advance(state, g.evidence(net, k, rec, obs), par)[2]
        t5 = now()
        if s is None:
            s = model.representation(base, head, x)[-1]
        continued = model.resume(base, x, future, s).numpy()
        t6 = now()
        clocks[0] += t3 - t2
        clocks[1] += t1 - t0 + t5 - t4
        clocks[2] += t2 - t1
        clocks[3] += t4 - t3
        clocks[4] += t6 - t5
        item = (
            rec.j,
            rec.z,
            pred,
            signs.numpy(),
            truth == pred,
            (signs == y).numpy(),
            choice,
            continued,
        )
        if audit:
            item += p, h, state[0], state[1], memory.trust, first, memory.s, val
        trace.append(item)
    return trace, logs, clocks


def same(a, b):
    return all(
        np.array_equal(i, j)
        for x, y in zip(a, b, strict=True)
        for i, j in zip(x, y, strict=True)
    )


def difference(a, b):
    return [
        sum(int((x[j] != y[j]).sum()) for x, y in zip(a, b, strict=True))
        for j in (0, 1, 2, 3, 6)
    ]


def verify(system, D, par, past, notes, blocks):
    view = View(system, "memory_keep", True)

    def run(hist, fixed, seq=blocks, fresh=False):
        ctx = View(system, "memory_rebuild", False) if fresh else view
        return chain(ctx, par, past, hist, seq, fixed, True)[:2]

    edit = notes.copy()
    edit[:40, 0] *= -1
    first, logs = run(notes, None)
    assert same(first, run(notes, None, fresh=True)[0])
    out = []
    for refs in (logs, None):
        second, _ = run(edit, refs)
        assert same(second, run(edit, refs, fresh=True)[0])
        assert same(first, run(notes, refs)[0])
        assert same(second, run(edit, refs)[0])
        assert all(
            np.array_equal(a[7], d[7]) for a, d in zip(first, second, strict=True)
        )
        out.extend(difference(first, second))
    assert out[3] == out[8] == 0
    changed = blocks.copy()
    dev, obs, event, x, y, future = blocks[2]
    z0 = x.clone()
    z0[:, 0] *= -1
    changed[2] = dev, obs, event, z0, y, future
    modified, _ = run(notes, None, changed)
    assert same(modified, run(notes, None, changed, True)[0])
    assert same(first, run(notes, None)[0])
    assert view.c.tolist() == [6, 30, 2]
    return [*out, *view.c.tolist(), *view.sizes()]


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = model.live.prepare(seed, rng)
    par = gate.train(system, D, rng, rate)
    rows = []
    for j, path in enumerate(model.data.paths(True)):
        args = model.draw(rng, system[-1], path, rate, j % 2 == 0)
        rows.append(verify(system, D, par, *args))
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, model.data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
