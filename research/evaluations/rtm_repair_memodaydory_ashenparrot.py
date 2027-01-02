"""Separate input preservation from predictive relationship learning."""

import json

import numpy as np
import rtm_repair_memodaydory_lumiswift as live
import rtm_repair_memodaydory_silverylark as delta
import torch

task, g, law, b, z, layer = live.task, live.g, live.law, live.b, live.z, live.layer
SEEDS = range(121701001, 121701005)
RATES = (0.06, 0.14, 0.22, 0.30)
SINGLE0 = (
    (7, 8, 22),
    (5, 22, 20),
    (22, 17, 1),
    (3, 15, 12),
    (9, 6, 0),
    (22, 4, 16),
    (21, 18, 8),
    (2, 9, 14),
    (19, 22, 11),
    (10, 20, 17),
    (13, 3, 22),
    (4, 0, 7),
)
SINGLE = tuple(((v + 11) % 23, (u + 11) % 23, (w + 11) % 23) for u, v, w in SINGLE0)
DOUBLE = tuple((23 + i, 23 + (i + 7) % 12, 23 + (i + 2) % 12) for i in range(12))


def paths(reverse):
    return DOUBLE if reverse else SINGLE


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.5, 0.78, 1.0], len(event.i)))


def features(base, head, x):
    v = base.layer(base.layer(x, 0), 1)
    _s, idx, y = delta.Prefix(base, head).end(v, False, False)
    assert np.array_equal(idx, np.arange(len(x)))
    return v[:, -1].numpy(), x[:, -1, :4].numpy(), y.reshape(len(x), 8)


def design(v, x, y):
    return [
        v,
        np.column_stack((v, x)),
        np.column_stack((v, x, y)),
        np.column_stack((v, np.sign(x))),
    ]


def ridge(h, o):
    return np.linalg.solve(h.T @ h + 1.0e-4 * np.eye(h.shape[1]), h.T @ o)


def fit(rows, obs):
    return [ridge(h, obs).tolist() for h in design(*rows)]


def decode(rows, par):
    return [np.sign(h @ a) for h, a in zip(design(*rows), par["maps"], strict=True)]


def train(system, D, rng, rate, reverse=True, details=False):
    base, _, _, net, _rho, k, wires = system
    data = []
    for old, _, batches in law.trainset(net, k, wires, rng, reverse, rate):
        rows = []
        for dev, obs, _, record, _ in batches:
            ev = pressure(record._replace(z=np.full_like(record.z, g.c.CANCEL)), rng)
            new = z.execute(dev, ev, ev.j)
            rows.append((dev, obs, ev, g.evidence(net, k, new, obs)))
        data.append((old, np.vstack([r[-1] for r in rows]), rows))
    par = law.fit(data, False)
    obs = np.vstack([r[1] for _, _, seq in data for r in seq])
    x, _ = g.l.extended(rng, obs, 8)
    f = features(base, system[1], x)
    par["maps"] = fit(f, obs)
    return (par, data, f) if details else par


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    base, head, D0, net, rho, k, _ = system
    results = []
    for rev in (False, True):
        wires = g.links(rng)
        system = (base, head, D0, net, rho, k, wires)
        par = train(system, D, rng, rate, rev)
        rows = []
        for u, v, w in paths(rev):
            old, notes = layer.history(rng, wires, u, rate)
            state = law.start(g.evidence(net, k, old, notes), par)
            hit = np.zeros((6, 3), int)
            counts = np.zeros((4, 3), int)
            for mode in (u, v, w, u):
                dev, obs = layer.data.draw(rng, wires, mode, rate)
                event = pressure(g.start(rng, dev), rng)
                rec = z.execute(dev, event, event.j)
                f = features(base, head, g.l.extended(rng, obs, 8)[0])
                twin = features(base, head, g.l.extended(rng, obs, 8)[0])
                p, h, state, _ = law.advance(state, g.evidence(net, k, rec, obs), par)
                weights = law.mix(p, h)
                cues = decode(f, par)
                for j, (a, d, e) in enumerate(
                    zip(
                        cues,
                        decode(twin, par),
                        decode((*f[:2], twin[2]), par),
                        strict=True,
                    )
                ):
                    counts[j] += [(a != obs).sum(), (a != d).sum(), (a != e).sum()]
                tabs = [
                    live.predict(weights, rho, c, par, True)
                    for c in [*cues, np.sign(f[1])]
                ]
                raw = task.table(net, k, weights, obs, par)
                assert np.max(abs(tabs[-1] - raw)) < 1.0e-10
                for j, tab in enumerate([*tabs, raw]):
                    ok = task.count(dev, rec, net, tab)
                    hit[j] += [ok[:, :, 0].sum(), ok[:, :, 1].sum(), ok.all(-1).sum()]
            rows.append({"hits": hit.tolist(), "counts": counts.tolist()})
        results.append(rows)
    return results


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
