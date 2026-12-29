"""Separate elapsed steps, live donors, and tied or unavailable memory on paired histories."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_bronzerail as run
import rtm_repair_memodaydory_fenchough as engine
import rtm_repair_memodaydory_wheatrobin as source
import torch
from rtm_repair_memodaydory_fenchough import (
    View,
    alter,
    contributions,
    core,
    differences,
    g,
    law,
    layer3,
    move,
    preference,
    prior,
    world,
    z,
)

base = run.base
SEEDS = range(138701001, 138701005)
RATES = (0.045, 0.135, 0.23, 0.285)


def paths():
    return [(23 + i, 23 + (i + 5) % 12, 23 + (i + 10) % 12) for i in range(12)]


def draw(rng, sr, wires, path, rate, shared):
    u, v, w = path
    past, notes = base.layer.history(rng, wires, u, rate)
    blocks = []
    for mode in (u, v, w, u):
        dev, obs = base.layer.data.draw(rng, wires, mode, rate)
        event = g.start(rng, dev)
        event = event._replace(
            due=event.due * rng.choice([0.41, 0.72, 0.96], len(event.i))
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
            assert np.count_nonzero(bank.s[1:, :, 0]) == 0
            assert np.array_equal(cue, obs)
            state = bank.s.copy()
            identity = bank.key
            assert identity[0] in (1, 2, 3) and identity[1] > 0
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
            assert bank.key == identity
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


def proposals(b, pi, j, other, active, i):
    d = float(0.25 * active * b[j])

    def rule(flag):
        return move(b, pi, j, d if flag else 0.0)

    options = [
        rule(flag) for flag in (j == 1, False, True, i < 2, i == 0, j != 1, i >= 2)
    ]
    mass = 0.25 * min(b[1], b[other]) * active if i else 0.0
    options.extend([move(b, pi, k, mass) for k in (1, other)])
    alternate = move(b, pi, 1, 0.25 * b[1] * active) if i else rule(False)
    options.append(alternate)
    return options


def crosses(z, j, shift, tau):
    rival = max(z[i] for i in (1, 2, 3) if i != j)
    return round(float(rival), 12) <= tau and round(
        float(z[j] - shift), 12
    ) <= tau < round(float(z[j]), 12)


def diagnose(view, par, past, notes, blocks, trace, logs):
    net, rho, k = view.system[3:6]
    start = run.restart(layer3.posterior(g.evidence(net, k, past, notes), par), par)
    pi = np.array(par["init_weights"])
    results = []
    for i in (0, 1, 2):
        ctx = start if not i else trace[i - 1][8:13]
        w = run.decode(ctx[3])
        parts = world.slots(ctx)
        rec = logs[i]
        dev, obs, event = blocks[i][:3]
        branch = source.choose(w, par, "memory")[1]
        first = world.likelihood(g.evidence(net, k, event, obs), par)
        end = world.likelihood(g.evidence(net, k, rec, obs), par)
        z0 = run.split.proof(parts, first, branch)
        z1 = run.split.proof(parts, end, branch)
        key = source.anticipate(w, z0)
        j = key[0]
        assert np.array_equal(np.array(key), trace[i][16])

        arrived = (rec.z != 0)[:, None]
        ab = run.split.proof(parts, np.where(arrived, end, first), branch)
        tb = run.split.proof(parts, np.where(arrived, first, end), branch)
        a, t = contributions([np.log(s[j] / (w @ s)) for s in (z0, ab, tb, z1)])
        hit = run.base.contradict(key, z1, w)
        group = 0 if not hit else 3 if abs(a - t) <= 1e-12 else 1 if a < t else 2
        b = world.norm(w * z1)
        other = 2 if i == 1 else max((2, 3), key=lambda u: b[u])
        rate = run.rules("memory", j, i)
        amount = 0.25 * min(b[1], b[other]) * hit if i else 0.0
        proposals0 = proposals(b, pi, j, other, hit, i)
        availability = (
            "missing"
            if i == 0
            else "tied"
            if np.array_equal(parts[2], parts[3])
            else "separate"
        )
        if i == 1:
            assert availability == "tied"
        direct = np.zeros(4)
        direct[other] = 0.8 * amount
        direct[1] = -0.8 * amount
        np.testing.assert_allclose(
            run.decode(proposals0[7]) - run.decode(proposals0[8]),
            direct,
            rtol=0.0,
            atol=1.0e-12,
        )
        target = proposals0[0]
        assert np.max(np.abs(target - trace[i][11])) < 1e-10
        base = move(b, pi, j, 0)
        origin = run.decode(base)
        revised = run.decode(target)
        shifted = 0.8 * b[j] * rate * hit
        assert abs(origin[j] - revised[j] - shifted) < 1.0e-12
        if (
            min(
                abs(float(origin[j] - shifted) - par["threshold"]),
                abs(float(origin[j]) - par["threshold"]),
            )
            > 2.0e-12
        ):
            assert crosses(origin, j, shifted, par["threshold"]) == (
                (round(float(origin[1:].max()), 12) > par["threshold"])
                != (round(float(revised[1:].max()), 12) > par["threshold"])
            )
        nxt = trace[i][8:13]
        dev, cue, ev, _, _, _, rank = blocks[i + 1]
        orig = g.evidence(net, k, ev, cue)
        pre = core.prepare(view.pre, ev)

        def make(v, pre=pre, nxt=nxt, orig=orig, cue=cue):
            bank = source.Bank(view.pre, pre, v)
            bank.route(world.slots(nxt), world.likelihood(orig, par), rho, cue, par)
            return bank

        def propose(v, make=make, dev=dev, ev=ev, rank=rank):
            return run.request(make(v), dev, ev, rank)

        requests = [propose(v) for v in proposals0]
        assert np.array_equal(requests[0], trace[i + 1][0])
        truth, side, seen = g.c.query(dev, dev.task)

        def score(v, d, dev=dev, ev=ev, make=make, side=side, seen=seen, truth=truth):
            response = z.execute(dev, ev, d)
            val = make(v).update(response).round(12)
            pred = g.c.infer(g.c.take(val, dev.task), side, seen)
            return pred == truth

        scores = [score(v, d) for v, d in zip(proposals0, requests, strict=True)]
        assert np.array_equal(scores[0], trace[i + 1][4])
        scores.extend((score(target, requests[1]), score(base, requests[0])))
        joint = [ok.all(-1) for ok in scores]
        pairs = [
            (0, 1),
            (0, 2),
            (2, 1),
            (0, 3),
            (0, 4),
            (0, 5),
            (7, 8),
            (0, 6),
            (0, 9),
            (10, 1),
            (0, 10),
            (11, 1),
            (0, 11),
        ]
        fixes = [differences(joint[u], joint[v]) for u, v in pairs]
        delta = [f - l for f, l in fixes]
        assert delta[0] == delta[9] + delta[10] == delta[11] + delta[12]
        for idx, condition in (
            (0, False),
            (1, True),
            (3, i < 2),
            (4, i == 0),
            (5, j != 1),
            (7, i >= 2),
        ):
            assert delta[idx] == (int(j == 1) - int(condition)) * delta[2]
        assert np.array_equal(requests[0], requests[2 if j == 1 else 1])
        modes = [
            run.CODES.index(source.choose(run.decode(v), par, "memory"))
            for v in proposals0
        ]
        moves = [int((requests[u] != requests[v]).sum()) for u, v in pairs[:9]]
        if not hit:
            assert not any(moves) and not any(sum(f) for f in fixes)
        results.append(
            {
                "group": group,
                "available": availability,
                "leader": int(j),
                "other": int(other),
                "dose": float(rate),
                "pos": i,
                "evidence": [int(run.base.contradict(key, u, w)) for u in (ab, tb, z1)],
                "margin": float(np.max(abs(run.decode(target) - run.decode(base)))),
                "threshold": [
                    int(round(float(run.decode(v)[1:].max()), 12) > par["threshold"])
                    for v in proposals0
                ],
                "cuts": [contrast(scores, requests, u, v) for u, v in pairs[:9]],
                "contrib": [a, t],
                "n": int(arrived.sum()),
                "moves": moves,
                "branch": modes,
                "fixes": fixes,
                "singles": [
                    differences(scores[0][:, :, u], scores[1][:, :, u]) for u in (0, 1)
                ],
                "masses": [float(b[j] * rate * hit), float(amount)],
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
