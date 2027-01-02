"""Intervene on a proposed relation and replay histories with suffix invalidation."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_mossywren as run
import rtm_repair_memodaydory_rosepewee as old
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
prior = old.prior
SEEDS = range(125501001, 125501005)


class View(old.View):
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
            row if self.mode == "memory" else None,
            signs,
            q if self.mode == "memory" else None,
        )
        self.views[i] = x.clone(), value, s
        return value, s


def chain(view, par, past, notes, blocks, fixed=None, audit=False):
    base, _head, _, net, _rho, k, _ = view.system
    mode = view.mode
    start = now()
    evidence = g.evidence(net, k, past, notes)
    ctx = (
        law.start(evidence, par)
        if mode in ("raw", "adapter")
        else layer3.init(evidence, par)
    )
    clocks = [0, now() - start, 0, 0, 0]
    trace = []
    logs = []
    for i, (dev, obs, event, x, y, future) in enumerate(blocks):
        t0 = now()
        first = g.evidence(net, k, event, obs)
        t1 = now()
        (cue, row, signs, q), s = view.features(i, x, par)
        prepared = core.prepare(view.pre, event)
        _tab, bank = run.build(
            mode, view.system, par, view.pre, prepared, ctx, cue, first, row, s, q
        )
        if audit:
            assert np.array_equal(cue, obs)
            state = bank.s.copy()
        choice = b.t.choose(event, bank.score(dev.task, event))
        t2 = now()
        rec = z.execute(dev, event, choice) if fixed is None else fixed[i]
        logs.append(rec)
        truth, side, seen = g.c.query(dev, dev.task)
        t3 = now()
        val = run.update(mode, bank, rec).round(12)
        pred = g.c.infer(g.c.take(val, dev.task), side, seen)
        t4 = now()
        ctx = run.advance(mode, ctx, first, g.evidence(net, k, rec, obs), par)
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
            item += (*ctx, state, bank.s, val)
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
        future[:, 5] *= -1
    changed[2] = dev, obs, event, x, y, future
    return changed


def intervene(system, par, past, notes, blocks, trace, logs):
    net, rho, k = system[3:6]
    pre = core.setup(net)
    ctx = layer3.init(g.evidence(net, k, past, notes), par)
    count = np.zeros(9, int)
    for pack, item, rec in zip(blocks, trace, logs, strict=True):
        dev, obs, ev = pack[:3]
        view = core.prepare(pre, ev)
        index = layer3.route(ctx, par, "external")[0]
        other = "no_recent" if index != 2 else "no_long"
        fixed, _, _ = layer3.plan(ctx, par, rho, obs, other)
        same = core.Channel(pre, view, fixed)
        assert np.array_equal(b.t.choose(ev, same.score(dev.task, ev)), rec.j)
        matched = same.update(rec).round(12)
        assert np.max(abs(matched - item[-1])) < 1.0e-10 and np.array_equal(
            matched >= 0, item[-1] >= 0
        )
        count[index] += 1
        if index:
            name = "no_recent" if index == 2 else "no_long"
            alt, next_index, _ = layer3.plan(ctx, par, rho, obs, name)
            assert next_index != index
            bank = core.Channel(pre, view, alt)
            j = b.t.choose(ev, bank.score(dev.task, ev))
            use = z.execute(dev, ev, j)
            val = bank.update(rec).round(12)
            val2 = core.Channel(pre, view, alt).update(use).round(12)
            t, side, seen = g.c.query(dev, dev.task)
            p1 = g.c.infer(g.c.take(val, dev.task), side, seen)
            p2 = g.c.infer(g.c.take(val2, dev.task), side, seen)
            correct = item[4].all(-1)
            count[3:] += [
                int((rec.j != j).sum()),
                int((rec.z != use.z).sum()),
                int((p1 != item[2]).sum()),
                int((p2 != item[2]).sum()),
                int(((p1 == t).all(-1) & ~correct).sum()),
                int((~(p1 == t).all(-1) & correct).sum()),
            ]
        ctx = item[8:11]
    return count.tolist()


def verify(system, D, par, past, notes, blocks):
    view = View(system, "memory_keep", True)

    def read(hist, fixed, seq=blocks, fresh=False):
        ctx = View(system, "memory_rebuild", False) if fresh else view
        return chain(ctx, par, past, hist, seq, fixed, True)[:2]

    edit = notes.copy()
    edit[:28, 2] *= -1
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
    return [
        *out,
        *view.c.tolist(),
        *view.sizes(),
        *intervene(system, par, past, notes, blocks, first, logs),
    ]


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
