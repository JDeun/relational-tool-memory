"""Tune key rotations on executed responses, separating history training."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_silverfrancolin as rates
import rtm_repair_memodaydory_teakgrebe as route
import rtm_repair_memodaydory_tealrail as past
import torch

gen, m, b, fit = rates.gen, route.m, route.b, route.m.fit
SEEDS = range(103701001, 103701005)
GRID = list(product([0.0, -1.0, 1.0], range(3)))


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
            rows.append((weights, obs, x, cue, args, plain, q, lik))
    p, obs, x, cue, args, plain, q, lik = zip(*rows, strict=True)
    p = np.vstack(p)
    bits = torch.cat(cue).numpy()
    tab = fit.t.tables(k, p @ gen.P, np.vstack(obs))
    tree = fit.t.tree(p @ gen.P @ k[15].T, bits)
    return {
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


def offset(val, key, mode):
    if mode == "fixedkey":
        return 1 - (val[:, :, 0] * 12).round().long()
    return (key + int(mode == "rotated")) % 3


def grid(data, pair):
    s = m.f.prefix(data["args"])[0]
    val = b.vec(data["feat"])

    def loss(table):
        return float(past.losses(data, table).mean())

    def pick(f, choices):
        return choices[np.argmin(np.array([f(c) for c in choices]).round(13))]

    def cost(p):
        y = route.tail(data["args"], s, val, p[0], False, p[1])[1]
        return loss(m.read(y.numpy(), data["bits"]))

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
    pair = rates.fit(rates.sample(net, k, wires, rng, a))
    return grid(work(system, rng, c, pair), pair)


def score(system, data, params):
    bits, args = data["bits"], data["args"]
    val = b.vec(data["feat"])
    gain, key = params["key"]
    tables = {
        "raw": data["tab"],
        "adapter": data["tree"],
        "calibrated": fit.scaled(data["tab"], params["tab"]),
        "tree": fit.scaled(data["tree"], params["tree"]),
        "no_feedback": m.read(val.numpy(), bits),
    }
    errors = []
    for name in ("memory", "external", "rotated", "fixedkey"):
        general, out = route.circuit(
            args, val, gain, name == "external", offset(val, key, name)
        )
        if name == "memory":
            ref = out
        if name == "external":
            errors.append(float(abs(out - ref).max()))
        pred = fit.a.replay(system[0], data["x"], general) @ system[1]
        target = data["plain"] @ system[1]
        assert torch.equal(pred.sign(), target.sign())
        errors.append(float(abs(pred - target).max()))
        tables[name] = m.read(out.numpy(), bits)
    assert max(errors) < 1.0e-10
    return {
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
