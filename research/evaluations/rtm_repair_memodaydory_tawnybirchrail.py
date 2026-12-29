"""Separate request, readout, interaction and carryover for a joint policy."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_fenchough as engine
import rtm_repair_memodaydory_saffroncoastlark as run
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
SEEDS = range(149301001, 149301005)
RATES = (0.055, 0.145, 0.215, 0.275)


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
            due=event.due * rng.choice([0.495, 0.785, 0.925], len(event.i))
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
        tab, bank, action_tab, action_bank = run.build(
            mode, view.system, par, view.pre, prepared, ctx, cue, first, row, s, q
        )
        view.routes.append(getattr(bank, "branch", "--"))
        if audit:
            assert np.array_equal(bank.trace, ctx[3])
            assert np.count_nonzero(bank.s[1:, :3, 0]) == 0
            assert np.array_equal(cue, obs)
            state = bank.s.copy()
            identity = bank.levels * 0.5
            assert np.array_equal(identity, bank.s[:, 3, 0, 0])
        choice = world.prev.world.best(
            world.prev.world.tied(event, action_bank.score(dev.task, event)), rank
        )
        t2 = now()
        rec = z.execute(dev, event, choice) if fixed is None else fixed[i]
        logs.append(rec)
        truth, side, seen = g.c.query(dev, dev.task)
        t3 = now()
        if mode == "memory" and tab is not action_tab:
            bank.install(tab)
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


def screen(switch):
    local = switch["rule"]
    global0 = switch["pooled"]["choice"]
    score = np.asarray(switch["paired"])
    result = []
    for j, k in enumerate(local):
        gain = score[:, j, k] - score[:, j, global0]
        result.append(k if gain.sum() > gain.max() else global0)
    return result


def direction(x, p, mask, base_p, plus, minus):
    n = len(x)
    j = np.arange(n - 1)
    j = j + (j >= np.arange(n)[:, None])
    mu = x.mean(1)
    old = (mu / (mu + x @ p))[j]
    old = old - old.mean(1, keepdims=True)
    r = run.similarity_rates(x / mu[:, None], np.arange(n), j)
    dev = r - r.mean(1, keepdims=True)
    scale = np.linalg.norm(old, axis=1) * np.linalg.norm(dev, axis=1)
    agreement = np.divide(
        (old * dev).sum(1), scale, out=np.zeros(n), where=scale > 1.0e-14
    )
    alpha = mask[:, None] * 0.25
    u = alpha * (1.0 + dev)
    err = np.max(np.abs(u.sum(1) - alpha[:, 0] * (n - 1)))
    assert err < 1.0e-12
    m = mu[j, None]
    y = x[j]
    rest = m - y
    b = (1.0 - alpha[:, :, None]) * y + alpha[:, :, None] * m
    z = np.divide(
        (alpha * dev)[:, :, None] * rest, b, out=np.zeros_like(b), where=b > 0
    )
    assert np.max(np.abs(z)) < 1.0
    even = 0.5 * np.log1p(-z * z).sum(1)
    odd = np.arctanh(z).sum(1)
    loss = 0.0
    for sign, expected in ((1.0, plus), (-1.0, minus)):
        ref = base_p * np.exp(even + sign * odd)
        ref /= ref.sum(1, keepdims=True)
        loss = max(loss, np.max(np.abs(ref - expected)))
    assert loss < 1.0e-12
    width = np.ptp(even + odd, axis=1)
    tv = 0.5 * np.abs(plus - base_p).sum(1)
    limit = np.tanh(width / 4.0)
    assert (tv <= limit + 1.0e-12).all()
    return width, u.std(axis=1), [float(err), float(loss)], tv, limit, agreement


def diagnose(view, par, past, notes, blocks, trace, logs):
    net, rho, k = view.system[3:6]
    start = run.restart(layer3.posterior(g.evidence(net, k, past, notes), par), par)
    ctx = start
    results = []
    for i, (dev, obs, event, _, _, _, rank) in enumerate(blocks):
        saved = start if not i else trace[i - 1][8:13]
        parts = world.slots(ctx)
        w = run.decode(ctx[3])
        x = world.likelihood(g.evidence(net, k, event, obs), par)
        values = run.data(parts, w, x)
        rule, read_rule = run.source_pair(par, "memory")
        pick, r, mask = run.similar(values, x, rule)
        literal0, p0, m0 = run.literal_similar(parts, w, x, rule)
        np.testing.assert_allclose(pick, literal0, atol=1.0e-11, rtol=0.0)
        np.testing.assert_array_equal(r, p0)
        np.testing.assert_array_equal(mask, m0)
        if i == 0:
            assert np.array_equal(mask * 0.5, trace[i][16])
        pre = core.prepare(view.pre, event)
        half = [0] * 4
        policy = [
            half,
            rule,
            [1] * 4,
            [2] * 4,
            par["robust"],
            par["cv_read"],
            read_rule,
            par["cv_request"],
        ]
        tables = [
            run.live.predict(
                (
                    run.decide(values, v)
                    if n in (4, 5, 7)
                    else run.similar(values, x, v)
                )[0],
                rho,
                obs,
                par,
                True,
            )
            for n, v in enumerate(policy)
        ]
        options = [
            run.request(core.Channel(view.pre, pre, t), dev, event, rank)
            for t in tables
        ]
        arms = [(1, 6), (0, 0), (0, 6), (1, 0), (2, 2), (3, 3), (4, 4), (7, 5)]
        req = [options[u] for u, _ in arms]
        if i == 0:
            assert np.array_equal(req[0], logs[i].j)
        other = run.data(world.slots(saved), run.decode(saved[3]), x)

        def table(v, other=other, obs=obs, x=x):
            return run.live.predict(run.similar(other, x, v)[0], rho, obs, par, True)

        base0 = table(half)
        sel = run.request(core.Channel(view.pre, pre, base0), dev, event, rank)
        selected = run.request(
            core.Channel(view.pre, pre, table(rule)), dev, event, rank
        )
        contrasts = []
        distributions = []
        for style, control in (
            ("flat", rule),
            ("roll", rule),
            ("reverse", rule),
            ("flat", par["flat"]),
            ("history", rule),
            ("history", par["center"]),
            ("peer", rule),
            ("peer", par["peer"]),
        ):
            vals, _, lev = (
                run.peers(values, x, control)
                if style == "peer"
                else run.similar(values, x, control, policy=style)
            )
            if control is rule:
                np.testing.assert_array_equal(lev, mask)
            t = run.live.predict(vals, rho, obs, par, True)
            distributions.append(vals)
            contrasts.append(
                (t, run.request(core.Channel(view.pre, pre, t), dev, event, rank))
            )
        extent, spread, errors, tv, limit, corr = direction(
            x, values[1], mask, distributions[0], pick, distributions[2]
        )
        groups = np.where(mask == 0, 0, 1 + (corr > 0.0).astype(int) + (corr > 0.5))
        records = {}
        for q in req + [sel] + [o[1] for o in contrasts]:
            if q.tobytes() not in records:
                records[q.tobytes()] = z.execute(dev, event, q)
        replies = [records[v.tobytes()] for v in req]
        if i == 0:
            assert np.array_equal(replies[0].z, logs[i].z)
        tables = [tables[j] for _, j in arms]
        truth, side, seen = g.c.query(dev, dev.task)

        def check(t, rec, dev=dev, side=side, seen=seen, truth=truth, pre=pre):
            val = core.Channel(view.pre, pre, t).update(rec).round(12)
            return g.c.infer(g.c.take(val, dev.task), side, seen) == truth

        scores = [check(t, rec) for t, rec in zip(tables, replies, strict=True)]
        if i == 0:
            assert np.array_equal(scores[0], trace[i][4])
        pairs = [(0, 1), (2, 1), (3, 1), (3, 2), (3, 0), (0, 4), (0, 5), (0, 7), (0, 6)]
        idx = np.arange(len(r))
        assert np.array_equal(req[0], np.stack([req[k] for k in (1, 4, 5)])[mask, idx])
        constant = (1, 4, 5)
        read_mask = np.asarray(read_rule)[r]
        grid = np.stack(
            [
                np.stack([check(tables[l], replies[j]) for l in constant])
                for j in constant
            ]
        )
        assert np.array_equal(scores[0], grid[mask, read_mask, idx])
        assert np.array_equal(scores[2], grid[0, read_mask, idx])
        assert np.array_equal(scores[3], grid[mask, 0, idx])
        h = [int(t.all(-1).sum()) for t in scores]
        np.testing.assert_array_equal(selected, logs[i].j)
        np.testing.assert_array_equal(check(table(read_rule), logs[i]), trace[i][4])
        assert sel.tobytes() in records
        ref = int(check(base0, records[sel.tobytes()]).all(-1).sum())
        h_total = h[:]
        seq = int(trace[i][4].all(-1).sum())
        effects = [h[0] - h[1], seq - h[0], seq - ref, ref - h[1], seq - h[1]]
        assert sum(effects[:2]) == sum(effects[2:4]) == effects[4]
        if i == 0:
            assert effects[1] == effects[3] == 0
        ctx = run.advance(
            "external", ctx, None, g.evidence(net, k, replies[1], obs), par, None, i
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
            pick = r == j
            a1, a2, ref = [scores[k][pick].all(-1) for k in (0, 3, 1)]
            band.append([int(pick.sum()), *differences(a1, ref), *differences(a2, ref)])
        matched = []
        spans = []
        disagreement = []
        for t, rq in contrasts:
            ok = check(t, records[rq.tobytes()])
            match = rq == req[0]
            gain = scores[0].all(-1) & ~ok.all(-1)
            lost = ~scores[0].all(-1) & ok.all(-1)
            if not matched:
                for g0 in range(4):
                    use = groups == g0
                    spans.append(
                        [
                            int(use.sum()),
                            float(spread[use].sum()),
                            float(extent[use].sum()),
                            int((~match & use).sum()),
                            int(gain[use].sum()),
                            int(lost[use].sum()),
                            float(tv[use].sum()),
                            float(limit[use].sum()),
                        ]
                    )
            if len(matched) == 4:
                for g0 in range(4):
                    use = groups == g0
                    current = scores[0].all(-1)
                    from_action = check(t, records[req[0].tobytes()]).all(-1)
                    from_read = check(tables[0], records[rq.tobytes()]).all(-1)
                    before = ok.all(-1)
                    np.testing.assert_array_equal(from_read[match], current[match])
                    np.testing.assert_array_equal(from_action[match], before[match])
                    if g0 == 0:
                        assert match[use].all()
                        for check0 in (current, from_action, from_read):
                            np.testing.assert_array_equal(check0[use], before[use])

                    def gap(value, use=use, before=before):
                        return int(value[use].sum() - before[use].sum())

                    ag = gap(from_action)
                    rg = gap(from_read)
                    d0 = gap(current)
                    disagreement.append(
                        [
                            int(use.sum()),
                            int((~match & use).sum()),
                            int(gain[use].sum()),
                            int(lost[use].sum()),
                            ag,
                            rg,
                            d0,
                            d0 - ag - rg,
                        ]
                    )
            matched.append(
                [int(scores[0][:, :, k].sum() - ok[:, :, k].sum()) for k in (0, 1)]
                + [
                    int(gain.sum()),
                    int(lost.sum()),
                    int((~match).sum()),
                    int(gain[match].sum()),
                    int(lost[match].sum()),
                ]
            )
        interaction = h_total[0] - h_total[2] - h_total[3] + h_total[1]
        results.append(
            {
                "pos": i,
                "disagreement": disagreement,
                "spans": spans,
                "errors": errors,
                "matched": matched,
                "effects": effects,
                "interaction": interaction,
                "executed": len(records),
                "cuts": cuts,
                "splits": splits,
                "band": band,
                "masks": [
                    int(a.sum()) for a in (mask == 0, mask == 1, mask == 2, mask != 0)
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
    edit[:17, 3] *= -1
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
    return dict(
        rows=rows,
        calibration=par["calibration"],
        switch=par["switch"],
        answer=par["answer"],
        acquire=par["acquire"],
        cross=par["cross"],
        all_readers=par["all_readers"],
        robust=par["robust"],
        safe=screen(par["switch"]),
        paired_request=par["paired_request"],
        paired_read=par["paired_read"],
        bounds=par["bounds"],
        cv_request=par["cv_request"],
        cv_read=par["cv_read"],
        held=par["held"],
        held_floor=par["held_floor"],
        power=par["power"],
        power_floor=par["power_floor"],
        **{
            k: par[k]
            for k in [
                "peer",
                "peer_floor",
                "source",
                "source_hits_floor",
                "source_floor",
                "hit_source",
                "hit_power",
                "brier_floor",
                "limited",
                "limited_floor",
                "hit_limited",
                "limited_hits_floor",
                "flat",
                "flat_floor",
                "former",
                "guarded",
                "former_floor",
                "center",
                "center_floor",
                "geo",
                "geo_floor",
                "use_forward",
                "direction_floor",
            ]
        },
    )


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
