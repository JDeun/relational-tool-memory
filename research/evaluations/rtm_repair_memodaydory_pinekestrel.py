"""Selective replay with independent keys for tokens and causal evidence."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_kitesnipe as ref
import rtm_repair_memodaydory_silverylark as delta
import torch

core = delta.core
g, b, z, layer, data, law, live = (
    delta.g,
    delta.b,
    delta.z,
    delta.layer,
    delta.data,
    delta.law,
    delta.live,
)
SEEDS = range(121101001, 121101005)


def payload(t):
    if isinstance(t, tuple):
        return sum(map(payload, t))
    if isinstance(t, np.ndarray):
        return t.nbytes
    if t is None:
        return 0
    return t.untyped_storage().nbytes()


class View:
    def __init__(self, system, D, mode):
        self.system = system
        self.D = D
        self.mode = mode
        self.inner = mode in ("memory", "uncached", "light")
        self.memo = mode not in ("uncached", "refresh")
        self.group = mode not in (
            "light",
            "fast",
            "uncached",
            "refresh",
            "full",
            "matched",
        )
        self.cache = delta.Prefix(*system[:2])
        self.views = {}
        self.first = {}
        self.c = np.zeros(6, int)
        self.pre = core.setup(system[3]) if mode not in ("full", "matched") else None
        self.aux = ref.fast.prepare(system[3]) if mode == "matched" else None

    def evidence(self, i, event):
        bits = (event.hist[0], event.i, event.y)
        if i in self.first:
            key, value = self.first[i]
            if all(np.array_equal(x, y) for x, y in zip(key, bits, strict=True)):
                self.c[4] += 1
                return value
            self.c[5] += 1
        self.c[3] += 1
        value = core.prepare(self.pre, event)
        if self.group:
            self.first[i] = tuple(x.copy() for x in bits), value
        return value

    def features(self, i, x):
        if i in self.views:
            key, value = self.views[i]
            if torch.equal(x, key):
                self.c[1] += 1
                return value
            self.c[2] += 1
        self.c[0] += 1
        base, _head, D0 = self.system[:3]
        u = base.layer(x, 0)
        vec = base.layer(u, 1)
        if self.mode == "raw":
            cue = None
        elif self.mode == "adapter":
            cue = (u[:, -1] @ D0).sign().numpy()
        else:
            cue = (vec[:, -1] @ self.D).numpy()
        slot = self.cache.end(vec)
        value = cue, slot if self.inner else slot[0]
        if self.memo:
            self.views[i] = x.clone(), value
        return value

    def sizes(self):
        prefix = (
            0
            if self.cache.key is None
            else payload((self.cache.key, self.cache.state, self.cache.history))
        )
        return [
            prefix,
            sum(map(payload, self.views.values())),
            sum(map(payload, self.first.values())),
        ]

    def size(self):
        return sum(self.sizes())


def chain(view, par, past, notes, blocks, fixed=None, audit=False):
    _base, _head, _, net, rho, k, _wires = view.system
    mode = view.mode
    start = now()
    state = law.start(g.evidence(net, k, past, notes), par)
    clocks = [0, now() - start, 0, 0]
    trace = []
    logs = []
    for i, (dev, obs, event, x, y) in enumerate(blocks):
        t0 = now()
        p, h, _, _ = law.advance(state, g.evidence(net, k, event, obs), par)
        weights = law.mix(p, h)
        t1 = now()
        cue, slot = view.features(i, x)
        if mode == "raw":
            tab = data.task.table(net, k, weights, obs, par)
        elif mode == "adapter":
            tab = (1 - par["eps"]) * g.fit.t.tree(weights @ g.P @ k[15].T, cue) + par[
                "eps"
            ] / 16
        else:
            tab = live.predict(weights, rho, cue, par, True)
            if mode != "no_feedback":
                tab = data.mix(tab, data.estimate(cue, par)[1])
        if mode in ("full", "matched"):
            signs = slot
            post = core.old.direct(core.old.posterior(net, event), tab)
            if mode == "matched":
                score = ref.fast.finish(*ref.fast.plan(post, dev.task, event, view.aux))
            else:
                score = core.old.score(net, post, dev, event)
        else:
            prepared = view.evidence(i, event)
            if view.inner:
                memory = delta.State(view.pre, prepared, tab, slot)
                signs = slot[0]
                if audit:
                    first = memory.s.copy()
            else:
                signs = slot
                memory = core.Channel(view.pre, prepared, tab)
            score = memory.score(dev.task, event)
        choice = b.t.choose(event, score)
        t2 = now()
        rec = z.execute(dev, event, choice) if fixed is None else fixed[i]
        logs.append(rec)
        truth, side, seen = g.c.query(dev, dev.task)
        t3 = now()
        if mode in ("full", "matched"):
            val = b.decode(net, rec, tab)
        elif view.inner:
            memory.update(rec)
            val = memory.answer()
            if audit:
                second = memory.s.copy()
        else:
            val = memory.update(rec)
        val = val.round(12)
        pred = g.c.infer(g.c.take(val, dev.task), side, seen)
        t4 = now()
        state = law.advance(state, g.evidence(net, k, rec, obs), par)[2]
        t5 = now()
        clocks[0] += t3 - t2
        clocks[1] += t1 - t0 + t5 - t4
        clocks[2] += t2 - t1
        clocks[3] += t4 - t3
        row = (
            rec.j,
            rec.z,
            pred,
            signs.numpy(),
            truth == pred,
            (signs == y).numpy(),
            choice,
        )
        if audit:
            assert view.inner
            row += p, h, state[0], state[1], first, second, val
        trace.append(row)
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
    view = View(system, D, "memory")

    def run(hist, fixed, seq=blocks, fresh=False):
        ctx = View(system, D, "uncached") if fresh else view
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
        out.extend(difference(first, second))
    assert out[3] == out[8] == 0
    changed = blocks.copy()
    dev, obs, event, x, y = blocks[2]
    z0 = x.clone()
    z0[:, 0] *= -1
    changed[2] = dev, obs, event, z0, y
    modified, _ = run(notes, None, changed)
    assert same(modified, run(notes, None, changed, True)[0])
    assert same(first, run(notes, None)[0])
    modified_events = blocks.copy()
    outcome = np.where(event.y == 1, -1, 1)
    modified_events[2] = dev, obs, event._replace(y=outcome), x, y
    altered, _ = run(notes, None, modified_events)
    assert same(altered, run(notes, None, modified_events, True)[0])
    assert same(first, run(notes, None)[0])
    assert view.c.tolist() == [6, 38, 2, 6, 38, 2]
    return [*out, *view.c.tolist(), *view.sizes()]


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    par = data.train(system, D, rng, rate)
    rows = []
    for j, path in enumerate(data.paths(True)):
        args = delta.draw(rng, system[-1], path, rate, j % 2 == 0)
        rows.append(verify(system, D, par, *args))
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
