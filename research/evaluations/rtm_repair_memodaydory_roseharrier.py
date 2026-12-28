"""Test causal edits to log odds separately from edits to the underlying experiences."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_marshwhistler as run
import rtm_repair_memodaydory_rosepewee as old
import torch

core, layer3, world, g, b, z, law = (
    run.core,
    run.layer3,
    run.world,
    run.g,
    run.c.m.b,
    run.z,
    run.c.m.law,
)
prior = old.prior
SEEDS = range(132901001, 132901005)
RATES = (0.03, 0.135, 0.235, 0.31)


def draw(rng, sr, wires, path, rate, shared):
    past, notes, blocks = world.draw(rng, wires, path, rate, shared)
    return past, notes, [(*row, world.ranks(sr)) for row in blocks]


def preference(trace):
    return np.array([t[11][0] > t[11][1] for t in trace])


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
        u, v, _row, signs, s, _q = layer3.representation(base, head, x)
        if self.mode == "raw":
            cue = x[:, -1, :4].sign().numpy()
        elif self.mode == "adapter":
            cue = (u @ d0).sign().numpy()
        else:
            cue = run.model.cue(v.numpy(), x[:, -1, :4].numpy(), par)
        value = cue, None, signs, None
        self.views[i] = x.clone(), value, s
        return value, s


def chain(view, par, past, notes, blocks, fixed=None, audit=False, probes=None):
    base, _head, _, net, _rho, k, _ = view.system
    mode = view.mode
    start = now()
    evidence = g.evidence(net, k, past, notes)
    ctx = (
        law.start(evidence, par)
        if mode in ("raw", "adapter")
        else run.prior.restart(layer3.posterior(evidence, par), par["old"])
        if mode == "old"
        else run.restart(layer3.posterior(evidence, par), par)
    )
    clocks = [0, now() - start, 0, 0, 0]
    trace = []
    logs = []
    shadow = ctx[3] if probes is not None else None
    last_hit = False
    for i, (dev, obs, event, x, y, future, rank) in enumerate(blocks):
        t0 = now()
        first = g.evidence(net, k, event, obs)
        t1 = now()
        (cue, row, signs, q), s = view.features(i, x, par)
        prepared = core.prepare(view.pre, event)
        _tab, bank = run.build(
            mode, view.system, par, view.pre, prepared, ctx, cue, first, row, s, q
        )
        if audit:
            assert np.array_equal(bank.trace, ctx[3])
            assert np.count_nonzero(bank.s[1:, :, 0]) == 0
            assert np.array_equal(cue, obs)
            state = bank.s.copy()
            identity = bank.key
            assert identity[0] in (1, 2, 3) and identity[1] > 0
        choice = world.prev.world.best(
            world.prev.world.tied(event, bank.score(dev.task, event)), rank
        )
        if probes is not None:
            ref = run.Bank(view.pre, prepared, shadow)
            ref.route(
                world.slots(ctx), world.likelihood(first, par), view.system[4], cue, par
            )
            reconsider = run.request(ref, dev, event, rank)
            distance = int((shadow != ctx[3]).any())
            if not last_hit:
                assert not distance and np.array_equal(choice, reconsider)
            other = run.Bank(view.pre, prepared, ctx[3])
            other.trace[:] = par["initial"]
            other.route(
                world.slots(ctx), world.likelihood(first, par), view.system[4], cue, par
            )
            alternative = run.request(other, dev, event, rank)
            moves = choice != alternative
            mass = (bank.read() != other.read()).any(1)
            if not i:
                assert not moves.any() and not mass.any()
        t2 = now()
        rec = z.execute(dev, event, choice) if fixed is None else fixed[i]
        logs.append(rec)
        truth, side, seen = g.c.query(dev, dev.task)
        t3 = now()
        val = run.update(mode, bank, rec).round(12)
        pred = g.c.infer(g.c.take(val, dev.task), side, seen)
        if probes is not None:
            proposed = z.execute(dev, event, alternative)
            same = run.Bank(view.pre, prepared, par["initial"])
            same.route(
                world.slots(ctx), world.likelihood(first, par), view.system[4], cue, par
            )
            assert np.array_equal(same.read(), other.read())
            a = (pred == truth).all(-1)
            row = [int(mass.sum()), int(moves.sum()), int((rec.z != proposed.z).sum())]
            for control, response in ((same, rec), (other, proposed)):
                score = control.update(response).round(12)
                btest = (g.c.infer(g.c.take(score, dev.task), side, seen) == truth).all(
                    -1
                )
                for mask in (moves, ~moves):
                    row.extend(
                        [
                            int((mask[:, None] & a & ~btest).sum()),
                            int((mask[:, None] & ~a & btest).sum()),
                        ]
                    )
            diff = int((choice != reconsider).sum())
            row.extend([int(last_hit), distance, diff])
            change = z.execute(dev, event, reconsider)
            for action in (rec, change):
                candidate = run.Bank(view.pre, prepared, shadow)
                candidate.route(
                    world.slots(ctx),
                    world.likelihood(first, par),
                    view.system[4],
                    cue,
                    par,
                )
                score = candidate.update(action).round(12)
                result = g.c.infer(g.c.take(score, dev.task), side, seen)
                if not distance:
                    assert np.array_equal(result, pred)
                ok = (result == truth).all(-1)
                row.extend([int((a & ~ok).sum()), int((ok & ~a).sum())])
            probes.append(row)
            shadow = run.advance(
                "matched", ctx, first, g.evidence(net, k, rec, obs), par, bank
            )[3]
        t4 = now()
        ctx = run.advance(mode, ctx, first, g.evidence(net, k, rec, obs), par, bank)
        if audit:
            assert bank.key == identity
            if probes is not None:
                last_hit = bank.hit
            if i == 0:
                assert ctx[1] is ctx[2] and not ctx[2].flags.writeable
            assert np.array_equal(bank.trace, ctx[3])
            assert np.array_equal(val, bank.answer().round(12))
            assert not np.shares_memory(bank.s, ctx[3])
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
            item += (*ctx, state, bank.s, val, np.array(identity))
        trace.append(item)
    return trace, logs, clocks


def alter(blocks, prefix=False):
    changed = blocks.copy()
    dev, obs, event, x, y, future, rank = blocks[2]
    if prefix:
        x = x.clone()
        x[:, 0] *= -1
    else:
        future = future.clone()
        future[:, 1] *= -1
    changed[2] = dev, obs, event, x, y, future, rank
    return changed


def verify(system, D, par, past, notes, blocks):
    view = View(system, "memory_keep", True)

    def read(hist, fixed, seq=blocks, fresh=False):
        ctx = View(system, "memory_rebuild", False) if fresh else view
        return chain(ctx, par, past, hist, seq, fixed, True)[:2]

    edit = notes.copy()
    edit[:21, 3] *= -1
    probes = []
    first, logs, _ = chain(view, par, past, notes, blocks, None, True, probes)
    assert len(probes) == 4 and sum(probes[0]) == 0
    assert prior.same(first, read(notes, None, fresh=True)[0])
    out = []
    changes = [int(preference(first).sum())]
    for refs in (logs, None):
        second, _ = read(edit, refs)
        assert prior.same(second, read(edit, refs, fresh=True)[0])
        assert prior.same(first, read(notes, refs)[0])
        assert prior.same(second, read(edit, refs)[0])
        assert all(
            np.array_equal(a[7], d[7]) for a, d in zip(first, second, strict=True)
        )
        out.extend(prior.difference(first, second))
        nshort = sum(
            int(not np.array_equal(t[10], u[10]))
            for t, u in zip(first, second, strict=True)
        )
        if refs is not None:
            assert nshort == 0
        changes.extend(
            [
                int(preference(second).sum()),
                int((preference(first) != preference(second)).sum()),
                sum(
                    int(not np.array_equal(t[11], u[11]))
                    for t, u in zip(first, second, strict=True)
                ),
                nshort,
            ]
        )
        for k in (13, 14, 15):
            changes.append(
                sum(
                    int(not np.array_equal(t[k], u[k]))
                    for t, u in zip(first, second, strict=True)
                )
            )
        for k in (True, False):
            old_ok = np.stack([r[4].all(-1) for r in first])
            new_ok = np.stack([r[4].all(-1) for r in second])
            sel = (
                np.stack([v[6] != u[6] for v, u in zip(first, second, strict=True)])
                == k
            )
            changes.extend(
                [
                    int(sel.sum()),
                    int((sel[:, :, None] & new_ok & ~old_ok).sum()),
                    int((sel[:, :, None] & old_ok & ~new_ok).sum()),
                ]
            )
        before = np.stack([r[4].all(-1) for r in first])
        after = np.stack([r[4].all(-1) for r in second])
        changes.extend([int((after & ~before).sum()), int((before & ~after).sum())])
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
    return [*out, *view.c.tolist(), *view.sizes(), *changes, *np.ravel(probes).tolist()]


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = world.live.prepare(seed, rng)
    sr = np.random.default_rng(seed + 10000)
    par = run.train(system, D, np.random.default_rng(seed + 30000), rate)
    rows = []
    for j, path in enumerate(world.paths()):
        args = draw(rng, sr, system[-1], path, rate, j % 2 == 0)
        rows.append(verify(system, D, par, *args))
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
