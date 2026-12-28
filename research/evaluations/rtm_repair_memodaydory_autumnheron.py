"""Fit a conditional observation score without reading a held-out tool answer."""

import json

import numpy as np
import rtm_repair_memodaydory_ashenparrot as data
import torch

task, g, law, b, z, layer, live, delta = (
    data.task,
    data.g,
    data.law,
    data.b,
    data.z,
    data.layer,
    data.live,
    data.delta,
)
core = delta.core
SEEDS = range(121901001, 121901005)


def sigmoid(u):
    return np.exp(-np.logaddexp(0, -u))


def logit(h):
    return np.log(h) - np.log1p(-h)


def objective(x, w, h, a, d):
    u = logit(h) + x @ w
    left = u + np.log(a)
    right = u + np.log(d)
    value = np.mean(np.logaddexp(0, left) - np.logaddexp(0, right)) + 0.01 * w @ w
    grad = x.T @ (sigmoid(left) - sigmoid(right)) / len(x) + 0.02 * w
    return float(value), grad


def regress(x, h, a, d):
    w = np.zeros(x.shape[1])
    for _ in range(48):
        _, grad = objective(x, w, h, a, d)
        w -= 0.8 * grad
    return w.tolist()


def design(p, r, y):
    return np.column_stack((np.ones(len(r)), np.log(r), p.max(1), y))


def ratio(p, like, par):
    return par["eps"] + (1 - par["eps"]) * 16 * (p * like).sum(1)


def train(system, D, rng, rate, reverse=True):
    par, seq, f = data.train(system, D, rng, rate, reverse, True)
    net, k = system[3], system[5]
    rows = []
    for old, _, batches in seq:
        state = law.start(old, par)
        for _, obs, event, like in batches:
            p, h, _, r = law.advance(state, g.evidence(net, k, event, obs), par)
            rows.append((p, h, r, ratio(p, like, par)))
            state = law.advance(state, like, par)[2]
    p, h, a, d = map(np.concatenate, zip(*rows))
    y = f[2]
    scale = np.maximum(y.std(0), 1.0e-6)
    x = design(p, a, (y - y.mean(0)) / scale)
    par.update(
        offset=y.mean(0).tolist(),
        scale=scale.tolist(),
        joint=regress(x, h, a, d),
        short=regress(x[:, :3], h, a, d),
    )
    return par


def trust(p, h, r, y, par, mode="joint"):
    if mode == "base":
        return h
    if mode == "always":
        return np.ones_like(h)
    if mode == "ignore":
        return np.zeros_like(h)
    x = design(p, r, (y - par["offset"]) / par["scale"])
    w = par[mode]
    return sigmoid(logit(h) + x[:, : len(w)] @ w)


def reveal(p, h, r, cue, y, rho, par, mode):
    mass = trust(p, h, r, y, par, mode)
    tab = live.predict(law.mix(p, mass), rho, cue, par, True)
    return tab, mass


def loss(w, r, d):
    return np.log1p(w * (r - 1)) - np.log1p(w * (d - 1))


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    base, head, d0, net, rho, k, _ = system
    results = []
    for rev in (False, True):
        wires = g.links(rng)
        system = (base, head, d0, net, rho, k, wires)
        par = train(system, D, rng, rate, rev)
        rows = []
        for u, v, w in data.paths(rev):
            old, notes = layer.history(rng, wires, u, rate)
            state = law.start(g.evidence(net, k, old, notes), par)
            hit = np.zeros((6, 3), int)
            losses = np.zeros(6)
            flags = np.zeros(4, int)
            for mode in (u, v, w, u):
                dev, obs = layer.data.draw(rng, wires, mode, rate)
                event = data.pressure(g.start(rng, dev), rng)
                rec = z.execute(dev, event, event.j)
                f = data.features(base, head, g.l.extended(rng, obs, 8)[0])
                twin = data.features(base, head, g.l.extended(rng, obs, 8)[0])
                p, h, _, r = law.advance(state, g.evidence(net, k, event, obs), par)
                both = g.evidence(net, k, rec, obs)
                d = ratio(p, both, par)
                cue = np.sign(f[1])
                refs = []
                for j, m in enumerate(
                    ("joint", "joint", "short", "base", "ignore", "always")
                ):
                    tab, c = reveal(
                        p, h, r, cue, twin[2] if j == 1 else f[2], rho, par, m
                    )
                    losses[j] += (loss(c, r, d) - loss(h, r, d)).sum()
                    ok = task.count(dev, rec, net, tab)
                    hit[j] += [ok[:, :, 0].sum(), ok[:, :, 1].sum(), ok.all(-1).sum()]
                    refs.append(c)
                flags += [
                    int((refs[0] > h).sum()),
                    int((refs[0] < h).sum()),
                    int((abs(refs[0] - refs[1]) > 1.0e-10).sum()),
                    int((refs[0] < 0.1).sum()),
                ]
                state = law.advance(state, both, par)[2]
            rows.append(
                {
                    "hits": hit.tolist(),
                    "counts": flags.tolist(),
                    "loss": losses.tolist(),
                }
            )
        results.append(rows)
    return results


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
