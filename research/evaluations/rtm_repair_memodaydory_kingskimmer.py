"""Use the joint distribution of four read errors, shrunk toward independent risks."""

import json

import numpy as np
import rtm_repair_memodaydory_lumiswift as live
import torch

task, g, law, b, z, layer = live.task, live.g, live.law, live.b, live.z, live.layer
SEEDS = range(118901001, 118901005)
RATES = (0.04, 0.12, 0.20, 0.28)
SINGLE = (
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
DOUBLE = tuple((23 + i, 23 + (i + 8) % 12, 23 + (i + 3) % 12) for i in range(12))
IX = np.arange(16)
XOR = IX[:, None] ^ IX
BITS = (IX[:, None] >> np.arange(4)) & 1


def paths(reverse):
    return DOUBLE if reverse else SINGLE


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.6, 0.85, 1.0], len(event.i)))


def mask(v):
    return g.f.index(abs(v) < 0.45)


def fit_errors(logit, obs):
    err = g.f.index(np.sign(logit)) ^ g.f.index(obs)
    counts = np.bincount(mask(logit) * 16 + err, minlength=256).reshape(16, 16)
    return {"risk": live.errors(logit, obs).tolist(), "counts": counts.tolist()}


def estimate(v, par):
    flips = np.array(par["risk"])[live.bins(v)]
    independent = np.where(BITS, flips[:, None], 1 - flips[:, None]).prod(2)
    counts = np.array(par["counts"])[mask(v)]
    joint = (counts + 16 * independent) / (counts.sum(1, keepdims=True) + 16)
    return independent, joint


def mix(tab, probs):
    return np.einsum("ni,nij->nj", probs, tab[:, XOR])


def train(system, D, rng, rate, reverse=True):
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
    logits = (base.layer(base.layer(x, 0), 1)[:, -1] @ D).numpy()
    par.update(fit_errors(logits, obs))
    return par


def tables(net, rho, k, weights, obs, logits, par):
    hard = live.predict(weights, rho, logits, par, True)
    risk = estimate(logits, par)
    return [
        mix(hard, risk[1]),
        mix(hard, risk[0]),
        hard,
        task.table(net, k, weights, obs, par),
    ], risk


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
            hit = np.zeros((4, 3), int)
            losses = np.zeros(2)
            counts = np.zeros(5, int)
            for mode in (u, v, w, u):
                dev, obs = layer.data.draw(rng, wires, mode, rate)
                event = pressure(g.start(rng, dev), rng)
                rec = z.execute(dev, event, event.j)
                x, _ = g.l.extended(rng, obs, 8)
                logits = (base.layer(base.layer(x, 0), 1)[:, -1] @ D).numpy()
                p, h, state, _ = law.advance(state, g.evidence(net, k, rec, obs), par)
                tabs, risk = tables(net, rho, k, law.mix(p, h), obs, logits, par)
                diff = np.sign(logits) != obs
                err = g.f.index(diff)
                counts += np.bincount(diff.sum(1), minlength=5)
                losses += [-np.log(prob[IX, err]).sum() for prob in risk]
                for j, tab in enumerate(tabs):
                    ok = task.count(dev, rec, net, tab)
                    hit[j] += [ok[:, :, 0].sum(), ok[:, :, 1].sum(), ok.all(-1).sum()]
            rows.append(
                {
                    "hits": hit.tolist(),
                    "counts": counts.tolist(),
                    "loss": losses.tolist(),
                }
            )
        results.append(rows)
    return results


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
