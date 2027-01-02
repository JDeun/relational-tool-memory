"""Compare first-reply recycling with the previous internal key at fixed evidence."""

import json

import numpy as np
import rtm_repair_memodaydory_blackhawk as key
import rtm_repair_memodaydory_meadowgull as m
import torch

g, b, c = m.world, m.b, m.c
SEEDS = range(112501001, 112501005)


def score(system, batch, e, p, rng):
    base, head, D, net, rho, k, _ = system
    dev, obs, _bad, record, _ = batch
    event = record._replace(z=np.full(len(obs), c.CANCEL))
    x, _ = g.l.extended(rng, obs, 8)
    trunk = base.layer(x, 0)
    bits = (trunk[:, -1] @ D).sign().numpy()
    x = base.layer(trunk, 1)
    args, plain = g.a.layer_inputs(base, x)
    a = g.signed(p, rho, bits)
    reads, live, _ = key.circuit(args, a, net, event, e)
    value, mass = key.recover(live, args)
    ref, t = key.external(net, event, a, args, e)
    assert np.array_equal(value, ref) and np.array_equal(t, mass)
    pred = g.fit.a.replay(base, x, reads) @ head
    err = float(abs(pred - plain @ head).max())
    assert err < 1.0e-10 and torch.equal(pred.sign(), (plain @ head).sign())
    a = a.round(9)
    z = 1 + key.score(net, event, a)
    recycled = (1 - e) * z / (e + (1 - e) * z)
    truth, side, seen = c.query(dev, dev.task)
    rows = []
    masks = []
    for tab in (
        key.full(value) / 16,
        key.full(ref) / 16,
        key.full(a * (1 - e)) / 16,
        key.full(a * recycled[:, None]) / 16,
        (1 - e) * g.fit.t.tables(k, p @ g.P, obs) + e / 16,
        (1 - e) * g.fit.t.tree(p @ g.P @ k[15].T, bits) + e / 16,
    ):
        val = c.take(b.decode(net, record, tab).round(12), dev.task)
        masks.append(val >= 0)
        ok = c.infer(val, side, seen) == truth
        rows.append([ok[:, :, 0].sum(), ok[:, :, 1].sum(), ok.all(2).sum()])
    return (
        np.asarray(rows),
        np.array(
            [
                (abs(mass - recycled) > 1e-8).sum(),
                (masks[0] != masks[3]).sum(),
                (masks[0] != masks[2]).sum(),
            ]
        ),
        err,
    )


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = g.setup(seed, rng)
    net, _, k, wires = system[3:]
    w = m.fit_rates(rng, net, k, wires, rate)[2:3]
    rows = []
    counts = np.zeros(3, dtype=int)
    errors = []
    for u, v in m.PATHS:
        initial, batches = m.stream(rng, net, k, wires, u, v, rate)
        l = np.vstack([t[-1] for t in batches])
        priors = np.array(
            [m.scan(m.reset(initial, 35), l, m.PAIR, e)[0] for e in m.LEVELS]
        )
        eps, p = m.aggregate(w, priors)
        block = []
        for i, batch in enumerate(batches):
            a, d, err = score(system, batch, eps[0], p[0, 16 * i : 16 * i + 16], rng)
            counts += d
            errors.append(err)
            block.append(a)
        rows.append(sum(block).tolist())
    return {"rows": rows, "counts": counts.tolist(), "error": max(errors)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, [0.06, 0.14, 0.22, 0.30], strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
