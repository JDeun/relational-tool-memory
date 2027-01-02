"""Before the first general read, couple the terminal delta to two posterior writes."""

import json

import numpy as np
import rtm_repair_memodaydory_kingskimmer as data
import rtm_repair_memodaydory_mistypipit as last
import rtm_repair_memodaydory_smokygull as plane
import torch

b, z, g, layer, task, live, law = (
    data.b,
    data.z,
    data.g,
    data.layer,
    data.task,
    data.live,
    data.law,
)
SEEDS = range(119101001, 119101005)


def posterior(net, event):
    return b.e.posterior(net, event)[1]


def direct(v, table):
    return g.d.norm(v * table[:, g.d.U])


def answer(net, post):
    return post @ net.target[b.e.FLIP]


def score(net, post, dev, event):
    return task.base_scores(net, post, dev, event)


def init(clean, q, table, v):
    cell = plane.Plane(clean.numpy(), q.numpy())
    cell.write(table)
    post, u = cell.update(v)
    return cell, post, u


def read(base, x, u, q, cell):
    return last.out(base, x, u, torch.from_numpy(cell.s), q)


def project(base, x, maps):
    args, u = last.project(base, x, maps)
    s = last.advance(x.new_zeros((len(x), 4, 3, 2)), args, 0, 7)
    s = last.advance(s, args, 7, 8)
    return s, args[0], u


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    base, head, _, net, rho, k, wires = system
    par = data.train(system, D, rng, rate)
    maps = last.compile_maps(base, head)
    rows = []
    errs = []
    for u, v, w in data.paths(True):
        old, notes = layer.history(rng, wires, u, rate)
        state = law.start(g.evidence(net, k, old, notes), par)
        total = np.zeros(8, int)
        for mode in (u, v, w, u):
            dev, obs, event, x, _, _args, plain = layer.batch(system, rng, mode, rate)
            event = data.pressure(event, rng)
            p, h, _, _ = law.advance(state, g.evidence(net, k, event, obs), par)
            tab = data.tables(
                net, rho, k, law.mix(p, h), obs, (x[:, -1] @ D).numpy(), par
            )[0][0]
            s, q, a = project(base, x, maps)
            ref = plain[:, -1] @ head
            v1 = posterior(net, event)
            cell, one, mass = init(s, q, tab, v1)
            original = direct(v1, tab)
            first = cell.read().copy()
            before = read(base, x, a, q, cell) @ head
            selected = b.t.choose(event, score(net, one, dev, event))
            alt = b.t.choose(event, score(net, original, dev, event))
            rec = z.execute(dev, event, selected)
            v2 = posterior(net, rec)
            two, _ = cell.update(v2, tab, mass)
            both = direct(v2, tab)
            out = answer(net, two)
            full = b.decode(net, rec, tab)
            after = read(base, x, a, q, cell) @ head
            future = layer.batch(system, rng, mode, rate)[5]
            clean = layer.old.follow(s, future)
            leak = (
                layer.old.follow(torch.from_numpy(cell.s), future) - clean
            ).abs().amax((1, 2, 3)) > 1.0e-10
            change = abs(first - cell.read()).max(1) > 1.0e-10
            total += [
                len(q),
                int((selected != alt).sum()),
                int(((out.round(12) >= 0) != (full.round(12) >= 0)).sum()),
                int(leak.sum()),
                int(change.sum()),
                int((rec.z == 0).sum()),
                int((change & (rec.z == 0)).sum()),
                int(
                    (before.sign() != ref.sign()).sum()
                    + (after.sign() != ref.sign()).sum()
                ),
            ]
            cell.undo()
            assert np.array_equal(cell.s, s.numpy())
            shift = layer.old.follow(torch.from_numpy(cell.s), future) - clean
            errs.append(
                [
                    float(abs(one - original).max()),
                    float(abs(two - both).max()),
                    float(abs(out - full).max()),
                    float(abs(before - ref).max()),
                    float(abs(after - ref).max()),
                    float(abs(shift).max()),
                ]
            )
            state = law.advance(state, g.evidence(net, k, rec, obs), par)[2]
        rows.append(total.tolist())
    assert np.max(errs) < 1.0e-10
    return {"rows": rows, "errors": np.max(errs, axis=0).tolist()}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
