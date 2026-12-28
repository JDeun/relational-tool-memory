"""Select a single residual dependence on training paths only."""

import json

import numpy as np
import rtm_repair_memodaydory_lumiswift as live
import torch

task, g, law, b, z, layer = live.task, live.g, live.law, live.b, live.z, live.layer
SEEDS = range(120301001, 120301005)
RATES = (0.03, 0.11, 0.19, 0.27)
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
SINGLE = tuple(((u + 4) % 23, (w + 4) % 23, (v + 4) % 23) for u, v, w in SINGLE0)
DOUBLE = tuple((23 + i, 23 + (i + 5) % 12, 23 + (i + 9) % 12) for i in range(12))
IX = np.arange(16)
XOR = IX[:, None] ^ IX
BITS = (IX[:, None] >> np.arange(4)) & 1


def paths(reverse):
    return DOUBLE if reverse else SINGLE


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.55, 0.8, 1.0], len(event.i)))


def adjust(flips, pair, scale):
    i, j, c = pair
    p, q = flips[:, i], flips[:, j]
    base = p * q
    delta = np.clip(
        scale * c,
        0.95 * (np.maximum(0, p + q - 1) - base),
        0.95 * (np.minimum(p, q) - base),
    )
    factors = np.where(BITS, flips[:, None], 1 - flips[:, None])
    both = factors[:, :, i] * factors[:, :, j] + delta[:, None] * np.where(
        BITS[:, i] == BITS[:, j], 1, -1
    )
    for k in range(4):
        if k not in (i, j):
            both *= factors[:, :, k]
    return both


def fit_errors(logit, obs):
    assert len(logit) % 24 == 0
    cut = 18 * (len(logit) // 24)
    err = np.sign(logit) != obs
    risk = live.errors(logit[:cut], obs[:cut])
    est = risk[live.bins(logit)]
    d = err[:cut] - est[:cut]
    pairs = [
        (i, j, float((d[:, i] * d[:, j]).mean()))
        for i in range(4)
        for j in range(i + 1, 4)
    ]
    pair = max(pairs, key=lambda a: abs(a[2]))
    grid = [0, 0.25, 0.5, 1]
    index = g.f.index(err[cut:])
    losses = [
        float(-np.log(adjust(est[cut:], pair, m)[np.arange(len(index)), index]).mean())
        for m in grid
    ]
    return {
        "risk": live.errors(logit, obs).tolist(),
        "pair_error": list(pair),
        "scale": grid[np.argmin(losses)],
        "valid": losses,
    }


def estimate(v, par):
    flips = np.array(par["risk"])[live.bins(v)]
    return np.where(BITS, flips[:, None], 1 - flips[:, None]).prod(2), adjust(
        flips, par["pair_error"], par["scale"]
    )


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
        results.append(
            {
                "rows": rows,
                "pair": par["pair_error"],
                "scale": par["scale"],
                "valid": par["valid"],
            }
        )
    return results


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
