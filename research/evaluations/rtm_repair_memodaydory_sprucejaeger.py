"""Cross readings with executed requests at an identical starting history."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_alpineprinia as run
import rtm_repair_memodaydory_fenchough as engine
import torch
from rtm_repair_memodaydory_fenchough import (
    View,
    alter,
    core,
    differences,
    g,
    law,
    layer3,
    preference,
    prior,
    world,
    z,
)

base = run.base
SEEDS = range(140301001, 140301005)
RATES = (0.035, 0.165, 0.205, 0.295)


def paths():
    return [(23 + i, 23 + (i + 4) % 12, 23 + (i + 9) % 12) for i in range(12)]


def draw(rng, sr, wires, path, rate, shared):
    u, v, w = path
    past, notes = base.layer.history(rng, wires, u, rate)
    blocks = []
    for mode in (u, v, w, u):
        dev, obs = base.layer.data.draw(rng, wires, mode, rate)
        event = g.start(rng, dev)
        event = event._replace(
            due=event.due * rng.choice([0.44, 0.76, 0.92], len(event.i))
        )
        x, y = g.l.extended(rng, obs, 8)
        if not blocks:
            prefix = x[:1, :7].clone()
        if shared:
            x[:, :7] = prefix
        future = engine.b.vec(rng.uniform(-1, 1, (len(x), 8, 8)))
        blocks.append((dev, obs, event, x, y, future, base.world.ranks(sr)))
    return past, notes, blocks


def chain(view, par, past, notes, blocks, fixed=None, audit=False):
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
    for i, (dev, obs, event, x, y, future, rank) in enumerate(blocks):
        t0 = now()
        first = g.evidence(net, k, event, obs)
        t1 = now()
        (cue, row, signs, q), s = view.features(i, x, par)
        prepared = core.prepare(view.pre, event)
        _tab, bank = run.build(
            mode, view.system, par, view.pre, prepared, ctx, cue, first, row, s, q
        )
        view.routes.append(getattr(bank, "branch", "--"))
        if audit:
            assert np.array_equal(bank.trace, ctx[3])
            assert np.count_nonzero(bank.s[1:, :3, 0]) == 0
            assert np.array_equal(cue, obs)
            state = bank.s.copy()
            identity = bank.dense.copy()
            assert np.array_equal(identity, bank.s[:, 3, 0, 0])
        choice = world.prev.world.best(
            world.prev.world.tied(event, bank.score(dev.task, event)), rank
        )
        t2 = now()
        rec = z.execute(dev, event, choice) if fixed is None else fixed[i]
        logs.append(rec)
        truth, side, seen = g.c.query(dev, dev.task)
        t3 = now()
        val = run.update(mode, bank, rec).round(12)
        pred = g.c.infer(g.c.take(val, dev.task), side, seen)
        t4 = now()
        ctx = run.advance(mode, ctx, first, g.evidence(net, k, rec, obs), par, bank, i)
        if audit:
            assert np.array_equal(identity, bank.s[:, 3, 0, 0])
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


def contrast(out, requests, a, b):
    change = requests[a] != requests[b]
    x, y = out[a], out[b]
    hx, hy = x.all(-1), y.all(-1)
    win, lose = differences(hx, hy)
    m = int((x != y).any(-1).sum())
    same_req = (~change)[:, None]
    return [
        int(change.sum()),
        m,
        win,
        lose,
        int((same_req & hx & ~hy).sum()),
        int((same_req & hy & ~hx).sum()),
    ]


def blend(parts, w, x):
    a = run.previous.excluded_product(x)
    p = sum(w[k] * parts[k] for k in (1, 2, 3)) + w[0] / x.shape[1]
    a *= p
    mass = a.sum(1, keepdims=True)
    if (mass <= 0).any():
        raise ValueError("empty mixture")
    return a / mass


def combine(fresh, past, alpha, ratio):
    z = 1.0 - alpha + alpha * ratio
    if (z <= 0.0).any():
        raise ValueError("empty mixture")
    posterior = (alpha * ratio / z)[:, None]
    return fresh * (1.0 - posterior) + past * posterior


def diagnose(view, par, past, notes, blocks, trace, logs):
    net, rho, k = view.system[3:6]
    start = run.restart(layer3.posterior(g.evidence(net, k, past, notes), par), par)
    results = []
    for i, (dev, obs, event, _, _, _, rank) in enumerate(blocks):
        ctx = start if not i else trace[i - 1][8:13]
        parts = world.slots(ctx)
        w = run.decode(ctx[3])
        x = world.likelihood(g.evidence(net, k, event, obs), par)
        pick, r, mask = run.select_prior(parts, w, x)
        literal0, p0, m0 = run.reference(parts, w, x)
        np.testing.assert_allclose(pick, literal0, atol=1.0e-11, rtol=0.0)
        np.testing.assert_allclose(r, p0, atol=1.2e-12, rtol=0.0)
        np.testing.assert_array_equal(mask, m0)
        assert np.array_equal(mask, trace[i][16])
        fresh = run.uniform_only(x)
        past = run.select_prior(parts, w, x, -1.0)[0]
        rev = run.select_prior(parts, w, x, opposite=True)[0]
        direct = run.split.read(parts, w, x, "ee", False)[0]
        previous = run.earlier.rediscover(parts, w, x)[0]
        soft = run.select_prior(parts, w, x, soft=True)[0]
        marg = blend(parts, w, x)
        alpha = 1.0 - w[0]
        check = run.common_prior(parts, w)
        evidence = 35 * (fresh @ check)
        np.testing.assert_allclose(
            marg, combine(fresh, past, alpha, evidence), atol=1.0e-12, rtol=0.0
        )
        np.testing.assert_allclose(
            soft, combine(fresh, past, 0.5, evidence), atol=1.0e-12, rtol=0.0
        )
        np.testing.assert_allclose(
            pick, np.where(mask[:, None], past, fresh), atol=1.0e-12, rtol=0.0
        )
        pre = core.prepare(view.pre, event)
        options = [pick, fresh, past, soft, rev, direct, previous, marg]
        tables = [run.live.predict(v, rho, obs, par, True) for v in options]
        req = [
            run.request(core.Channel(view.pre, pre, t), dev, event, rank)
            for t in tables
        ]
        assert np.array_equal(req[0], logs[i].j)
        replies = [z.execute(dev, event, r0) for r0 in req]
        truth, side, seen = g.c.query(dev, dev.task)

        def check(t, rec, dev=dev, side=side, seen=seen, truth=truth, pre=pre):
            val = core.Channel(view.pre, pre, t).update(rec).round(12)
            return g.c.infer(g.c.take(val, dev.task), side, seen) == truth

        scores = [check(t, rec) for t, rec in zip(tables, replies, strict=True)]
        assert np.array_equal(scores[0], trace[i][4])
        pairs = [(0, 1), (0, 2), (0, 4), (3, 0), (3, 1), (3, 2), (3, 5), (3, 6), (7, 3)]
        assert np.array_equal(req[0], np.where(mask, req[2], req[1]))
        assert np.array_equal(
            scores[0], np.where(mask[:, None, None], scores[2], scores[1])
        )
        cuts = [contrast(scores, req, u, v) for u, v in pairs]
        splits = []
        for u, v in pairs:
            h = scores[u].all(-1)
            b = scores[v].all(-1)
            d = check(tables[u], replies[v]).all(-1)
            e = check(tables[v], replies[u]).all(-1)
            splits.append(
                [differences(a0, a1) for a0, a1 in [(d, b), (h, d), (e, b), (h, e)]]
            )
        band = []
        for j in range(4):
            pick = np.searchsorted([0.5, 1.0, 2.0], r) == j
            a1, a2, ref = [scores[k][pick].all(-1) for k in (2, 3, 1)]
            band.append([int(pick.sum()), *differences(a1, ref), *differences(a2, ref)])
        results.append(
            {
                "pos": i,
                "cuts": cuts,
                "splits": splits,
                "band": band,
                "masks": [
                    int(a.sum())
                    for a in (r <= 0.5, r <= 1.0, (r > 0.5) & (r <= 1.0), mask)
                ],
                "hits": [
                    [int(a[:, :, 0].sum()), int(a[:, :, 1].sum()), int(a.all(-1).sum())]
                    for a in scores
                ],
            }
        )
    return results


def verify(system, D, par, past, notes, blocks):
    view = View(system, "memory_keep", True)

    def read(hist, fixed, seq=blocks, fresh=False):
        ctx = View(system, "memory_rebuild", False) if fresh else view
        return chain(ctx, par, past, hist, seq, fixed, True)[:2]

    edit = notes.copy()
    edit[:19, 3] *= -1
    first, logs, _ = chain(view, par, past, notes, blocks, None, True)
    probes = diagnose(view, par, past, notes, blocks, first, logs)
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
    return {"edit": [*out, *view.c.tolist(), *view.sizes(), *changes], "probes": probes}


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = world.live.prepare(seed, rng)
    sr = np.random.default_rng(seed + 10000)
    par = run.train(system, D, seed, rate)
    rows = []
    for j, path in enumerate(paths()):
        args = draw(rng, sr, system[-1], path, rate, j % 2 == 0)
        rows.append(verify(system, D, par, *args))
    return {"rows": rows, "calibration": par["calibration"]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
