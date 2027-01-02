"""Cross trust states with executed requests for a single transition at a time."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_rainpartridge as run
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
SEEDS = range(135101001, 135101005)
RATES = (0.05, 0.13, 0.20, 0.26)


def draw(rng, sr, wires, path, rate, shared):
    past, notes, blocks = run.split.draw(rng, wires, path, rate, shared)
    return past, notes, [(*row, world.ranks(sr)) for row in blocks]


def preference(trace):
    return np.array([t[11][0] > t[11][1] for t in trace])


class View(old.View):
    def __init__(self, system, arm, shared):
        super().__init__(system, arm, shared)
        self.routes = []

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
        ctx = run.advance(mode, ctx, first, g.evidence(net, k, rec, obs), par, bank)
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


def contributions(values):
    empty, arrived, expired, both = values
    a = 0.5 * ((arrived - empty) + (both - expired))
    t = 0.5 * ((expired - empty) + (both - arrived))
    assert abs(a + t - (both - empty)) < 1e-10
    return a, t


def move(base, pi, target, size):
    w = base.copy()
    assert 0 <= size <= w[target]
    w[target] -= size
    w[0] += size
    return run.encode(0.8 * w + 0.2 * pi)


def differences(a, b):
    return [int((a & ~b).sum()), int((b & ~a).sum())]


def probe(view, par, ctx, current, future, original, after):
    net, _rho, k = view.system[3:6]
    dev, cue, event, _, _, _, rank = current
    pre = core.prepare(view.pre, event)
    first = g.evidence(net, k, event, cue)

    def build(code):
        return run.build(
            code, view.system, par, view.pre, pre, ctx, cue, first, None, None, None
        )[1]

    def score(bank, record, device):
        truth, side, seen = g.c.query(device, device.task)
        val = bank.update(record).round(12)
        return g.c.infer(g.c.take(val, device.task), side, seen) == truth

    codes = run.split.PAIRS
    req = [run.request(build(code), dev, event, rank) for code in codes]
    assert np.array_equal(req[0], req[1]) and np.array_equal(req[2], req[3])
    records = [z.execute(dev, event, q) for q in req]
    current_scores = [
        score(build(code), rec, dev) for code, rec in zip(codes, records, strict=True)
    ]
    assert np.array_equal(current_scores[0], current_scores[1]) and np.array_equal(
        current_scores[2], current_scores[3]
    )
    fixed = score(build("hh"), records[0], dev)
    own = codes.index(run.choose(run.decode(ctx[3]), par, "memory"))
    assert own in (1, 2)
    assert np.array_equal(req[own], original[0]) and np.array_equal(
        current_scores[own], original[4]
    )
    states = [
        run.advance(code, ctx, first, g.evidence(net, k, rec, cue), par, build(code))
        for code, rec in zip(codes, records, strict=True)
    ]
    assert np.max(abs(states[own][3] - original[11])) < 1e-10
    other, x, ev, _, _, _, order = future
    prepared = core.prepare(view.pre, ev)
    obs = g.evidence(net, k, ev, x)
    future_scores = []
    future_requests = []
    for hypothesis in states:
        bank = run.build(
            "memory",
            view.system,
            par,
            view.pre,
            prepared,
            hypothesis,
            x,
            obs,
            None,
            None,
            None,
        )[1]
        j = run.request(bank, other, ev, order)
        future_requests.append(j)
        future_scores.append(score(bank, z.execute(other, ev, j), other))
    assert np.array_equal(future_requests[own], after[0]) and np.array_equal(
        future_scores[own], after[4]
    )
    current_ok = [v.all(-1) for v in current_scores]
    next_ok = [v.all(-1) for v in future_scores]
    pairs = [(1, 0), (3, 2), (2, 0), (3, 1), (own, 3 - own)]
    return {
        "eh": int(own == 1),
        "changed": int((req[0] != req[2]).sum()),
        "now": [
            differences(current_ok[2], current_ok[0]),
            differences(fixed.all(-1), current_ok[0]),
            differences(current_ok[2], fixed.all(-1)),
            differences(current_ok[own], current_ok[3 - own]),
        ],
        "changes": [
            int((future_requests[i] != future_requests[j]).sum()) for i, j in pairs
        ],
        "later": [differences(next_ok[i], next_ok[j]) for i, j in pairs],
    }


def diagnose(view, par, past, notes, blocks, trace, logs, random):
    net, rho, k = view.system[3:6]
    start = run.restart(layer3.posterior(g.evidence(net, k, past, notes), par), par)
    pi = np.array(par["init_weights"])
    results = []
    for i in range(3):
        ctx = start if not i else trace[i - 1][8:13]
        w = run.decode(ctx[3])
        parts = world.slots(ctx)
        rec = logs[i]
        dev, obs, event = blocks[i][:3]
        branch = run.choose(w, par, "memory")[1]
        first = world.likelihood(g.evidence(net, k, event, obs), par)
        end = world.likelihood(g.evidence(net, k, rec, obs), par)
        z0 = run.split.proof(parts, first, branch)
        z1 = run.split.proof(parts, end, branch)
        key = run.anticipate(w, z0)
        j = key[0]
        assert np.array_equal(np.array(key), trace[i][16])
        other = random.choice([u for u in range(1, 4) if u != j])
        arrived = (rec.z != 0)[:, None]
        ab = run.split.proof(parts, np.where(arrived, end, first), branch)
        tb = run.split.proof(parts, np.where(arrived, first, end), branch)
        a, t = contributions([np.log(s[j] / (w @ s)) for s in (z0, ab, tb, z1)])
        hit = run.contradict(key, z1, w)
        group = 0 if not hit else 3 if abs(a - t) <= 1e-12 else 1 if a < t else 2
        b = world.norm(w * z1)
        amount = min(b[j], b[other]) * 0.25 * hit
        target = move(b, pi, j, b[j] * 0.25 * hit)
        assert np.max(np.abs(target - trace[i][11])) < 1e-10
        base = move(b, pi, j, 0)
        proposals = [
            target,
            base,
            move(b, pi, other, b[other] * 0.25 * hit),
            move(b, pi, j, amount),
            move(b, pi, other, amount),
            move(b, pi, j, b[j] * 0.75 * hit),
        ]
        nxt = trace[i][8:13]
        dev, cue, ev, _, _, _, rank = blocks[i + 1]
        orig = g.evidence(net, k, ev, cue)
        pre = core.prepare(view.pre, ev)

        def make(v, pre=pre, nxt=nxt, orig=orig, cue=cue):
            bank = run.Bank(view.pre, pre, v)
            bank.route(world.slots(nxt), world.likelihood(orig, par), rho, cue, par)
            return bank

        def propose(v, make=make, dev=dev, ev=ev, rank=rank):
            return run.request(make(v), dev, ev, rank)

        requests = [propose(v) for v in proposals]
        assert np.array_equal(requests[0], trace[i + 1][0])
        truth, side, seen = g.c.query(dev, dev.task)

        def score(v, d, dev=dev, ev=ev, make=make, side=side, seen=seen, truth=truth):
            response = z.execute(dev, ev, d)
            val = make(v).update(response).round(12)
            pred = g.c.infer(g.c.take(val, dev.task), side, seen)
            return pred == truth

        scores = [score(v, d) for v, d in zip(proposals, requests, strict=True)]
        assert np.array_equal(scores[0], trace[i + 1][4])
        scores.extend((score(target, requests[1]), score(base, requests[0])))
        joint = [ok.all(-1) for ok in scores]
        pairs = [(0, 1), (0, 2), (3, 4), (0, 5), (6, 1), (0, 6), (7, 1), (0, 7)]
        fixes = [differences(joint[u], joint[v]) for u, v in pairs]
        delta = [f - l for f, l in fixes]
        assert delta[0] == delta[4] + delta[5] == delta[6] + delta[7]
        modes = [
            int(run.choose(run.decode(v), par, "memory") == "eh") for v in proposals
        ]
        moves = [int((requests[u] != requests[v]).sum()) for u, v in pairs[:4]]
        if not hit:
            assert not any(moves) and not any(sum(f) for f in fixes)
        results.append(
            {
                "group": group,
                "routes": probe(
                    view, par, ctx, blocks[i], blocks[i + 1], trace[i], trace[i + 1]
                ),
                "contrib": [a, t],
                "n": int(arrived.sum()),
                "moves": moves,
                "branch": modes,
                "fixes": fixes,
                "singles": [
                    differences(scores[0][:, :, u], scores[1][:, :, u]) for u in (0, 1)
                ],
                "masses": [
                    float(v) * hit for v in (b[j] * 0.25, b[other] * 0.25, amount)
                ],
            }
        )
    return results


def verify(system, D, par, past, notes, blocks, random):
    view = View(system, "memory_keep", True)

    def read(hist, fixed, seq=blocks, fresh=False):
        ctx = View(system, "memory_rebuild", False) if fresh else view
        return chain(ctx, par, past, hist, seq, fixed, True)[:2]

    edit = notes.copy()
    edit[:19, 3] *= -1
    first, logs, _ = chain(view, par, past, notes, blocks, None, True)
    probes = diagnose(view, par, past, notes, blocks, first, logs, random)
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
    par = run.train(system, D, np.random.default_rng(seed + 30000), rate)
    rows = []
    random = np.random.default_rng(seed + 60000)
    for j, path in enumerate(run.split.paths()):
        args = draw(rng, sr, system[-1], path, rate, j % 2 == 0)
        rows.append(verify(system, D, par, *args, random))
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
