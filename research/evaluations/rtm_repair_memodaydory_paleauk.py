"""One-coordinate gate in the recurrent state and a normalized tool layer."""

import json

import numpy as np
import rtm_repair_memodaydory_alderskimmer as old
import rtm_repair_memodaydory_whitesiskin as data
import torch

g, key, b, z, w = old.gen, old.route, old.b, old.z, old.w
c = g.c
SEEDS = range(113101001, 113101005)


def history(rng, wires, u, rate):
    dev, obs = data.draw(rng, wires, u, rate, 80)
    e = g.start(rng, dev)
    return z.execute(dev, e, e.j), obs


def start(net, k, event, obs, params):
    return data.initial(g.evidence(net, k, event, obs), params["eps"])


def batch(system, rng, mode, rate):
    base, _head, D, _net, _rho, _k, wires = system
    v, obs = data.draw(rng, wires, mode, rate)
    event = g.start(rng, v)
    x, _ = g.l.extended(rng, obs, 8)
    trunk = base.layer(x, 0)
    cue = (trunk[:, -1] @ D).sign()
    x = base.layer(trunk, 1)
    args, plain = g.a.layer_inputs(base, x)
    return v, obs, event, x, cue, args, plain


def frame(q):
    v = q[:, 0]
    rows = torch.arange(len(v))
    j = v.abs().argmax(1)
    i = (j + 1) % 3
    pivot = v[rows, j]
    return (
        (rows, 0, i, 0),
        (rows, 0, j, 0),
        torch.where(pivot != 0, v[rows, i] / pivot, 0.0),
    )


def replace(state, q, value):
    a, d, r = frame(q)
    saved = state[a]
    state[d] -= r * (value - saved)
    state[a] = value
    return saved


def read(state, q):
    return state[frame(q)[0]].numpy()


def normalized(net, event, a, e):
    table = key.full(a)
    q = b.e.posterior(net, event)[1]
    Z = (q * table[:, g.d.U]).sum(1)
    prob = (1 - e) * Z / (e + (1 - e) * Z)
    return prob, table / Z[:, None]


def mix(t, table):
    return (1 + t[:, None] * (table - 1)) / 16


def circuit(args, t, pre=None):
    s, _, reads = key.m.f.prefix(args) if pre is None else pre
    live = key.unroll(s, args, 7)
    q, k = args[:2]
    saved = replace(live, q[:, 7], b.vec(t))
    last = torch.where(
        (k != 0).any(dim=(1, 2, 4))[..., None], w.read(live, q[:, 7]), 0.0
    )
    return torch.stack([*reads, last], 1), live, saved


def calibrate(system, rng, rate):
    return data.learn(rng, system[3], system[5], system[6], rate)[1]


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = g.setup(seed, rng)
    base, head, _, net, rho, k, wires = system
    params = calibrate(system, rng, rate)
    pair, eps = params["pair"], params["eps"]
    errors = []
    leaks = np.zeros(8, dtype=int)
    counts = np.zeros((3, 3), dtype=int)
    for u, v in data.PATHS:
        past, notes = history(rng, wires, u, rate)
        s = g.reset(start(net, k, past, notes, params), 35)
        for mode in (u, v, np.where(np.arange(16) < 8, v, u), u):
            dev, obs, event, x, cue, args, plain = batch(system, rng, mode, rate)
            p = g.scan(s, g.evidence(net, k, event, obs), pair, eps)[0]
            a = g.signed(p, rho, cue.numpy())
            t, L = normalized(net, event, a, eps)
            q = args[0][:, 7]
            y, live, backup = circuit(args, t)
            assert backup.untyped_storage().nbytes() == len(a) * 8
            pred = g.fit.a.replay(base, x, y) @ head
            errors.append(float(abs(pred - plain @ head).max()))
            assert torch.equal(pred.sign(), (plain @ head).sign())
            tab = mix(read(live, q), L)
            assert np.array_equal(tab, mix(t, L))
            direct = (eps + (1 - eps) * key.full(a)) / 16
            j = key.choose(net, event, dev, tab)
            rec = z.execute(dev, event, j)
            for log in (event, rec):
                post = b.e.posterior(net, log)[1]
                r = g.d.norm(post * tab[:, g.d.U])
                d = g.d.norm(post * direct[:, g.d.U])
                errors.append(float(abs(r - d).max()))

            def answer(state, net=net, rec=rec, q=q, L=L, dev=dev):
                return (
                    c.take(
                        b.decode(net, rec, mix(read(state, q), L)).round(12), dev.task
                    )
                    >= 0
                )

            ref = answer(live)
            for i, value in enumerate((0 * t, 0 * t + 1, 1 - t)):
                alt = live.clone()
                replace(alt, q, b.vec(value))
                chosen = key.choose(net, event, dev, mix(read(alt, q), L))
                counts[i] += [
                    (t != value).sum(),
                    (j != chosen).sum(),
                    (answer(alt) != ref).sum(),
                ]
            clean = key.unroll(key.m.f.prefix(args)[0], args, 7)
            nextargs = batch(system, rng, u, rate)[5]
            target = old.follow(clean, nextargs)
            leaks += (
                ((target - old.follow(live, nextargs)).abs().amax((2, 3)) > 1.0e-10)
                .sum(0)
                .numpy()
            )
            replace(live, q, backup)
            errors.extend(
                [
                    float((live - clean).abs().max()),
                    float((target - old.follow(live, nextargs)).abs().max()),
                ]
            )
            s = g.scan(s, g.evidence(net, k, rec, obs), pair, eps)[1]
    assert max(errors) < 1.0e-10
    return {
        "error": max(errors),
        "leak": leaks.tolist(),
        "space": [backup.untyped_storage().nbytes() // len(a), L.nbytes // len(a)],
        "counts": counts.tolist(),
        "params": params,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
