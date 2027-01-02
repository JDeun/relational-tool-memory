"""Key continuation by context and suffix. Keep the ordinary recurrence separate."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_meadowpewee as prior
import rtm_repair_memodaydory_rainparrot as run
import torch

core, layer3, world, g, b, z, law = (
    run.core,
    run.layer3,
    run.world,
    run.g,
    run.b,
    run.z,
    run.law,
)
payload = prior.prior.payload
SEEDS = range(123901001, 123901005)


class View:
    def __init__(self, system, arm, shared):
        self.system = system
        self.mode = arm.split("_")[0]
        self.keep = arm.endswith("_keep")
        self.shared = shared
        self.pre = core.setup(system[3])
        self.views = {}
        self.outputs = {}
        self.c = np.zeros(6, int)

    def sizes(self):
        return [
            sum(payload(item[0]) for item in self.views.values()),
            sum(payload(item[1]) for item in self.views.values()),
            sum(payload(item[2]) for item in self.views.values()),
            sum(payload(item) for item in self.outputs.values()),
        ]

    def features(self, i, x, par):
        if i in self.views:
            key, value, s = self.views[i]
            if torch.equal(x, key):
                self.c[1] += 1
                return value, s
            self.c[2] += 1
            if self.outputs.pop(i, None) is not None:
                self.c[5] += 1
        self.c[0] += 1
        base, head, d0 = self.system[:3]
        u, v, row, signs, s, q = layer3.representation(base, head, x)
        if self.mode == "raw":
            cue = x[:, -1, :4].sign().numpy()
        elif self.mode == "adapter":
            cue = (u @ d0).sign().numpy()
        else:
            cue = run.model.cue(v.numpy(), x[:, -1, :4].numpy(), par)
        value = (
            cue,
            row if self.mode == "external" else None,
            signs,
            q if self.mode == "memory" else None,
        )
        self.views[i] = x.clone(), value, s
        return value, s

    def follow(self, i, x, future, s):
        if self.views[i][2] is not s or not torch.equal(x, self.views[i][0]):
            raise ValueError("prefix changed")
        if self.keep and i in self.outputs:
            key, result = self.outputs[i]
            if torch.equal(future, key):
                self.c[4] += 1
                return result
            self.c[5] += 1
        self.c[3] += 1
        out = run.model.resume(self.system[0], x, future, s).numpy()
        if self.keep:
            self.outputs[i] = future.clone(), out
        return out


def chain(view, par, past, notes, blocks, fixed=None, audit=False):
    base, _head, _, net, _rho, k, _ = view.system
    mode = view.mode
    start = now()
    ctx = law.start(g.evidence(net, k, past, notes), par)
    signal = np.zeros(8)
    clocks = [0, now() - start, 0, 0, 0]
    trace = []
    logs = []
    for i, (dev, obs, event, x, y, future) in enumerate(blocks):
        t0 = now()
        p, h, _, r = law.advance(ctx, g.evidence(net, k, event, obs), par)
        t1 = now()
        (cue, row, signs, q), s = view.features(i, x, par)
        prepared = core.prepare(view.pre, event)
        action, answer, memory, tab = run.plan(
            mode,
            view.system,
            par,
            view.pre,
            prepared,
            p,
            h,
            r,
            signal,
            (cue, row if row is not None else s[:, :, 0, :].numpy(), s, q),
        )
        if audit:
            first = memory.s.copy()
        choice = b.t.choose(
            event, run.step(view.pre, prepared, action, memory).score(dev.task, event)
        )
        j = choice if fixed is None else fixed[i].j
        if tab is not None:
            probs = world.forecast(view.pre, prepared, tab, event, j)
        t2 = now()
        rec = z.execute(dev, event, j) if fixed is None else fixed[i]
        logs.append(rec)
        truth, side, seen = g.c.query(dev, dev.task)
        t3 = now()
        val = run.update(view.pre, prepared, answer, memory, rec).round(12)
        pred = g.c.infer(g.c.take(val, dev.task), side, seen)
        t4 = now()
        ctx = law.advance(ctx, g.evidence(net, k, rec, obs), par)[2]
        if tab is not None:
            signal = layer3.carry(signal, probs, rec)
        t5 = now()
        continued = view.follow(i, x, future, s)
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
            full = torch.cat((x, future), 1)
            for j in range(3):
                full = base.layer(full, j)
            assert abs(continued - full[:, 8:].numpy()).max() < 1.0e-10
            item += p, h, ctx[0], ctx[1], signal, first, memory.s, val
        trace.append(item)
    return trace, logs, clocks


def alter(blocks, prefix=False):
    changed = blocks.copy()
    dev, obs, event, x, y, future = blocks[2]
    if prefix:
        x = x.clone()
        x[:, 0] *= -1
    else:
        future = future.clone()
        future[:, 3] *= -1
    changed[2] = dev, obs, event, x, y, future
    return changed


def verify(system, D, par, past, notes, blocks):
    view = View(system, "memory_keep", True)

    def read(hist, fixed, seq=blocks, fresh=False):
        ctx = View(system, "memory_rebuild", False) if fresh else view
        return chain(ctx, par, past, hist, seq, fixed, True)[:2]

    edit = notes.copy()
    edit[:32, 1] *= -1
    first, logs = read(notes, None)
    assert prior.same(first, read(notes, None, fresh=True)[0])
    out = []
    for refs in (logs, None):
        second, _ = read(edit, refs)
        assert prior.same(second, read(edit, refs, fresh=True)[0])
        assert prior.same(first, read(notes, refs)[0])
        assert prior.same(second, read(edit, refs)[0])
        assert all(
            np.array_equal(a[7], d[7]) for a, d in zip(first, second, strict=True)
        )
        out.extend(prior.difference(first, second))
    assert out[3] == out[8] == 0
    for prefix in (False, True):
        changed = alter(blocks, prefix)
        modified, _ = read(notes, None, changed)
        assert prior.same(modified, read(notes, None, changed, True)[0])
        assert prior.same(first, read(notes, None)[0])
        assert not np.array_equal(modified[2][7], first[2][7])
        if not prefix:
            assert all(
                np.array_equal(a, d)
                for a, d in zip(modified[2][:7], first[2][:7], strict=True)
            )
    assert view.c.tolist() == [6, 38, 2, 8, 36, 4]
    return [*out, *view.c.tolist(), *view.sizes()]


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = world.live.prepare(seed, rng)
    par = layer3.train(system, D, rng, rate)
    rows = []
    for j, path in enumerate(world.paths(True)):
        args = world.draw(rng, system[-1], path, rate, j % 2 == 0)
        rows.append(verify(system, D, par, *args))
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, world.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
