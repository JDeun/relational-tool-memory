"""Use one fixed sequence of executed interventions for every candidate law."""

import json

import numpy as np
import rtm_repair_memodaydory_heathlinnet as f
import torch

SEEDS = range(134301001, 134301003)
RATES = (0.085, 0.25)
LAWS = (f.HIGH, f.LOW, f.INSIDE)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = f.live.prepare(seed, rng)
    net, rho, k, wires = system[3:]
    par = f.c.train(system, D, np.random.default_rng(seed + 30000), rate)
    pre = f.core.setup(net)
    rank = np.random.default_rng(seed + 10000)
    mode = np.random.default_rng(seed + 20000)
    reorder = np.random.default_rng(seed + 40000)
    rows = []
    for split in (False, True):
        cells = [
            {"count": 0, "err": 0.0, "tv": 0.0, "requests": 0, "answers": 0}
            for _ in LAWS
        ]
        for i in range(12):
            old, notes = f.m.layer.history(rng, wires, 23 + i, rate)
            ctx = f.c.start(f.t.posterior(f.g.evidence(net, k, old, notes), par))
            w = np.ones(4) / 4
            for offset in (0, 1, 10, 0):
                rel = mode.integers(23, 35, 16) if split else 23 + (i + offset) % 12
                dev, obs = f.m.layer.data.draw(rng, wires, rel, rate)
                ev = f.g.start(rng, dev)
                ev = ev._replace(due=ev.due * rng.choice([0.54, 0.69, 0.96], 16))
                order = f.ranks(rank)
                x = f.likelihood(f.g.evidence(net, k, ev, obs), par)
                parts = f.slots(ctx)
                p = np.stack(parts)
                perm = reorder.permutation(len(x))
                reference = f.ternary.source(parts, w, x)
                q = f.source(parts, w, x)

                def ask(a, dev=dev, ev=ev, obs=obs, order=order):
                    bank = f.core.Channel(
                        pre,
                        f.core.prepare(pre, ev),
                        f.live.predict(a, rho, obs, par, True),
                    )
                    j = f.prev.world.best(
                        f.prev.world.tied(ev, bank.score(dev.task, ev)), order
                    )
                    return j, bank

                j, _ = ask(q)
                rec = f.z.execute(dev, ev, j)
                end = f.g.evidence(net, k, rec, obs)
                y = f.likelihood(end, par)
                alt = x.copy()
                alt[0] = y[0]
                base, bank = ask(reference)
                sig = bank.update(rec).round(12) >= 0
                for law, cell in zip(LAWS, cells, strict=True):
                    n = 4 if law is f.INSIDE else 3
                    a, z = f.source(parts, w, x, True, law)
                    b, t = f.source(parts, w, x, True, law, True)
                    v, h, m = f.literal(p, w, x, law)
                    l, logs = f.stable(p, w, x, law)
                    d = [
                        abs(u - vv).max()
                        for u, vv in zip(
                            f.literal(p, w, x[:n], law),
                            f.ternary.literal(p, w, x[:n]),
                            strict=True,
                        )
                    ]
                    err = max(
                        *d,
                        abs(a - b).max(),
                        abs(a - v).max(),
                        abs(a - l).max(),
                        abs(np.log(z) - logs).max(),
                        abs(t - z).max(),
                        abs(h - z).max(),
                        abs(np.log(m * (a * x).sum(1)) - np.log(w @ z)).max(),
                        abs(a[perm] - f.source(parts, w, x[perm], law=law)).max(),
                        abs(a[0] - f.source(parts, w, alt, law=law)[0]).max(),
                    )
                    assert err < 1.0e-10
                    acts, banks = zip(*(ask(u) for u in (a, b, v, l)), strict=True)
                    signs = [r.update(rec).round(12) >= 0 for r in banks]
                    assert (np.stack(acts) == acts[0]).all() and (
                        np.stack(signs) == signs[0]
                    ).all()
                    cell["count"] += 1
                    cell["err"] = max(cell["err"], float(err))
                    cell["tv"] += float(abs(a - reference).sum() * 0.5)
                    cell["requests"] += int((acts[0] != base).sum())
                    cell["answers"] += int((signs[0] != sig).sum())
                w = 0.75 * f.norm(w * f.evidence(parts, y)) + 0.25 / 4
                ctx = f.commit(ctx, end, par["eps"], ctx[3])
        assert len(cells) == 3 and all(c["count"] == 48 for c in cells)
        rows.append(cells)
    assert len(rows) == 2
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
