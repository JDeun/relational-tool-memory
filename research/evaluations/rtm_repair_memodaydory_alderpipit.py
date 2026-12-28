"""Encode an active tree on a parallel relation state inside miniature Dory."""

import json

import numpy as np
import rtm_repair_memodaydory_foggyrail as a
import rtm_repair_memodaydory_mulberrylark as m
import rtm_repair_memodaydory_poplarowl as i
import torch

t, d, s, h, f, e, c = a.t, a.d, a.s, a.h, a.f, a.e, a.c
SEEDS = range(92301001, 92301005)


def write(tab, g):
    tables, idx = m.approximations(tab)
    edges = m.TREES[idx]
    mom = tab @ m.FEATURES
    state = np.column_stack(
        [g * mom[:4], g[:, m.I[edges]] * g[:, m.J[edges]] * mom[4:][edges]]
    )
    return state, idx, tables


def restore(mem, idx):
    mu = mem[:, :4]
    z = mu[:, None, :] * m.S
    q = (1 + z).prod(2) / 16
    for k, edge in enumerate(m.TREES[idx]):
        j, l = m.EDGES[edge]
        q *= (
            1 + z[:, :, j] + z[:, :, l] + mem[:, 4 + k, None] * m.PRODUCT[:, edge]
        ) / ((1 + z[:, :, j]) * (1 + z[:, :, l]))
    return q


def read(net, r, q):
    return d.norm(e.posterior(net, r)[1] * q[:, d.U]) @ net.target[e.FLIP]


def assess(rng, system, net, k, wires, u, v):
    base, head, heads = system
    old, g, prior = t.past(rng, wires, u, v)
    ledger = t.execute(old, prior, prior.j)
    past, _ = i.inputs(rng, g)
    _, dec = i.states(system, past)

    def learned(rec, sign):
        return s.table(k, s.trust(net, k, rec, sign))

    tab = learned(ledger, dec[0])
    dev, obs, r = t.future(rng, wires, v, 96)
    x, y = i.inputs(rng, obs)
    original = i.j.forward(base, x) @ head
    x = base.layer(x, 0)
    first = (x[:, -1] @ heads[0]).sign().numpy()
    mem, idx, tables = write(tab, first)
    x = base.layer(x, 1)
    p = restore(mem, idx)
    post = d.norm(e.posterior(net, r)[1] * p[:, d.U])
    chosen = t.choose(r, t.utility(post, dev.task, net, t.possible(net, r)))
    log = t.execute(dev, r, chosen)
    x = base.layer(x, 2)
    general = x[:, -1] @ head
    assert torch.equal(original, general)
    out = {"tree": read(net, log, p)}
    late = (x[:, -1] @ heads[2]).sign().numpy()
    controls = {
        "external": (first, tables["tree"]),
        "exact": (first, tab),
        "raw": (obs, learned(ledger, g)),
        "late": (late, m.approximations(learned(ledger, dec[2]))[0]["tree"]),
        "marginal": (first, tables["marginal"]),
        "remove": (first, np.full(16, 1 / 16)),
        "reverse": (-first, tables["tree"]),
        "swap": (first, tables["tree"][f.index(np.roll(f.S, 1, axis=1))]),
    }
    diff = {}
    for name, (sign, lookup) in controls.items():
        act = a.select(net, r, sign, dev.task, lookup)
        diff[name] = int((act != chosen).sum())
        out[name] = a.read(net, t.execute(dev, r, act), sign, lookup)
    out["output"] = a.read(net, t.execute(dev, r, r.j), first, tables["tree"])
    diff["output"] = int((chosen != r.j).sum())
    err = float(abs(out["tree"] - out["external"]).max())
    assert err < 1.0e-11 and diff["external"] == 0
    y0 = ledger.y
    ids = np.flatnonzero(y0)
    pos = ids[-1] if len(ids) else 0

    def edit(value):
        y1 = y0.copy()
        if len(ids):
            y1[pos] = value
        rec = ledger._replace(y=y1)
        ww = s.trust(net, k, rec, dec[0])
        state, n, _ = write(s.table(k, ww), first)
        result = read(net, log, restore(state, n))
        answer = c.infer(c.take(result, dev.task), *c.query(dev, dev.task)[1:])
        return n, tuple(z.tobytes() for z in (ww, state, result, answer)), result

    bad, good, drop = [edit(j) for j in (-y0[pos], y0[pos], c.CANCEL)]
    assert (
        good[:2] == edit(y0[pos])[:2]
        and drop[:2] == edit(c.CANCEL)[:2]
        and bad[:2] == edit(-y0[pos])[:2]
    )
    assert np.array_equal(out["tree"], good[2])

    def pred(x):
        return c.take(x, dev.task) >= 0

    assert np.array_equal(pred(out["tree"]), pred(out["external"]))
    return {
        "scores": h.grade(dev, out, "output"),
        "general": int((general.sign() == y).sum()),
        "diff": diff,
        "error": err,
        "edited": int((pred(bad[2]) != pred(good[2])).sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system = i.fit(seed, rng)
    net, rho = t.train(rng)
    k = f.kernel(rho)
    wires = f.links(rng)
    return [assess(rng, system, net, k, wires, u, v) for u, v in t.PATHS]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report([trial(z) for z in seeds], seeds, "tree", 96)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
