"""Fit the device gate on executed responses, separating history training."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_silverfrancolin as rates
import rtm_repair_memodaydory_tealrail as past
import rtm_repair_memodaydory_whitethrush as route
import torch

gen, m, b, fit = route.gen, route.m, route.b, route.m.fit
SEEDS = range(105301001, 105301005)
GRID = [(t, k, 1.0) for t in (-2.0, -0.02, 0.0, 0.02) for k in (1, 0)] + [(2.0, 1, 1.0)]


def sample(net, k, wires, rng, paths):
    out = []
    for i, (u, v) in enumerate(paths):
        old, g = gen.history(rng, wires, u)
        p = gen.prior(net, k, old, g)
        cut = rng.integers(1, 16)
        back = np.where(np.arange(16) < cut, v, u)
        blocks = []
        for mode in (u, v, back if i % 2 else v, u if i % 2 else v):
            dev, obs = gen.draw(rng, 16, wires, mode)
            event = gen.start(rng, dev)
            log = gen.z.execute(dev, event, event.j)
            joint = gen.evidence(net, k, log, obs)
            blocks.append((dev, obs, log, joint))
        out.append((p, blocks))
    return out


def work(system, rng, pairs, pair):
    _base, _head, _, net, rho, k, wires = system
    rows = []
    for u, v in pairs:
        old, g = gen.history(rng, wires, u)
        p = gen.prior(net, k, old, g)
        state = p
        for mode in [u, v, np.where(np.arange(16) < rng.integers(1, 16), v, u)]:
            dev, obs, event, x, cue, args, plain = gen.batch(system, rng, mode)
            weights, _ = rates.scan(state, p, gen.evidence(net, k, event, obs), pair)
            tab = fit.t.tables(k, weights @ gen.P, obs)
            act = b.t.choose(event, gen.reward(net, event, dev, tab))
            event = event._replace(j=act)
            record = fit.z.execute(dev, event, act)
            q, lik = fit.extract(net, event, record)
            _, state = rates.scan(state, p, gen.evidence(net, k, record, obs), pair)
            target = b.t.target(net, dev.task)
            rows.append((weights, obs, x, cue, args, plain, q, lik, target))
    p, obs, x, cue, args, plain, q, lik, target = zip(*rows, strict=True)
    p = np.vstack(p)
    bits = torch.cat(cue).numpy()
    tab = fit.t.tables(k, p @ gen.P, np.vstack(obs))
    tree = fit.t.tree(p @ gen.P @ k[15].T, bits)
    return {
        "signal": route.signals(p, rho, bits, np.vstack(q), np.vstack(target)),
        "tab": tab,
        "tree": tree,
        "feat": m.features(p, rho),
        "bits": bits,
        "post": np.vstack(q),
        "lik": np.vstack(lik),
        "x": torch.cat(x),
        "plain": torch.cat(plain),
        "args": tuple(torch.cat(v) for v in zip(*args, strict=True)),
    }


def grid(data, pair):
    pre = m.f.prefix(data["args"])

    def loss(table):
        return float(past.losses(data, table).mean())

    def pick(f, choices):
        return choices[np.argmin(np.array([f(c) for c in choices]).round(13))]

    def cost(p):
        return loss(route.circuit(data["args"], data["signal"], p, pre=pre)[1])

    return {
        "pair": pair,
        "key": pick(cost, GRID),
        "tab": pick(lambda z: loss(fit.scaled(data["tab"], z)), past.TEMP),
        "tree": pick(lambda z: loss(fit.scaled(data["tree"], z)), past.TEMP),
    }


def trainsets(rng):
    options = [
        p for p in product(range(22), repeat=2) if p[0] != p[1] and p not in gen.PATHS
    ]
    paths = [options[i] for i in rng.choice(len(options), 48, replace=False)]
    return paths[:24], paths[24:]


def calibrate(system, rng):
    net, _, k, wires = system[3:]
    a, c = trainsets(rng)
    pair = rates.fit(sample(net, k, wires, rng, a))
    return grid(work(system, rng, c, pair), pair)


def score(system, data, params):
    bits, args = data["bits"], data["args"]
    val = b.vec(data["feat"])
    rule = params["key"]
    tables = {
        "raw": data["tab"],
        "adapter": data["tree"],
        "calibrated": fit.scaled(data["tab"], params["tab"]),
        "tree": fit.scaled(data["tree"], params["tree"]),
        "no_feedback": m.read(val.numpy(), bits),
    }
    errors = []
    for name in ("memory", "external", "always", "impact", "ignore"):
        choice = {
            "always": (-2.0, 0, 1.0),
            "impact": (-2.0, 1, 1.0),
            "ignore": (2.0, 0, 1.0),
        }.get(name, rule)
        general, out, on, _ = route.circuit(
            args, data["signal"], choice, name == "external"
        )
        if name == "memory":
            ref = out
            count = int(on.sum())
        if name == "external":
            errors.append(float(abs(out - ref).max()))
        pred = fit.a.replay(system[0], data["x"], general) @ system[1]
        target = data["plain"] @ system[1]
        assert torch.equal(pred.sign(), target.sign())
        errors.append(float(abs(pred - target).max()))
        tables[name] = out
    assert max(errors) < 1.0e-10
    return {
        "count": count,
        "error": max(errors),
        "params": params,
        "test": {
            name: float(past.losses(data, tab).mean()) for name, tab in tables.items()
        },
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    with torch.no_grad():
        params = calibrate(system, rng)
        return score(system, work(system, rng, gen.PATHS, params["pair"]), params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
