"""Undo displacement of ordinary coordinates only after both tool reads."""

import json

import numpy as np
import rtm_repair_memodaydory_snowcrane as fast
import torch

gen, route, m, w, b, z = fast.gen, fast.base, fast.m, fast.w, fast.b, fast.z
SEEDS = range(111701001, 111701004)
SLOTS = [*range(11), 12]


def inject(state, args, a, net, event, eps):
    q, _, v, _, beta = args
    n = route.frame(q[:, 7])[2]
    ordinary = route.payload(state, n).flatten(1)[:, SLOTS]
    update = state.new_zeros((len(state), 16))
    update[:, :11] = b.vec(a.round(9))
    update[:, 12] = 1 - eps
    update[:, SLOTS] -= ordinary
    live = state + n @ update.view(len(state), 4, 2, 2)
    actual = route.payload(live, n).flatten(1)[:, :11].numpy().round(9)
    s = b.vec(route.response(route.score(net, event, actual)))
    for j in (1, 2):
        x = beta[:, 7, j, 3, None] * v[:, 7, j, 3]
        alpha = s * x[:, 0] / (0.01 + (x * x).sum(1))
        live[:, 3, :, 0] += n[:, 3, :, 0] * (alpha * x[:, 0])[:, None]
    return live, ordinary


def restore(live, q, ordinary):
    n = route.frame(q)[2]
    change = live.new_zeros((len(live), 16))
    change[:, SLOTS] = ordinary - route.payload(live, n).flatten(1)[:, SLOTS]
    return live + n @ change.view(len(live), 4, 2, 2)


def circuit(args, a, net, event, eps):
    state, _, reads = m.f.prefix(args)
    state = route.unroll(state, args, 7)
    live, backup = inject(state, args, a, net, event, eps)
    q, k = args[:2]
    last = torch.where(
        (k != 0).any(dim=(1, 2, 4))[..., None], w.read(live, q[:, 7]), 0.0
    )
    return torch.stack([*reads, last], 1), live, backup


def follow(s, args):
    vals = []
    for j in range(8):
        if j == 7:
            s = s * args[3][:, j, :, None, None]
        s = route.unroll(s, args, j)
        vals.append(w.read(s, args[0][:, j]))
    return torch.stack(vals, 1)


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    base, head, _, net, rho, k, wires = system
    params = gen.calibrate(system, rng)
    pair, eps = params["pair"], params["eps"]
    errors = []
    leaks = np.zeros(8, dtype=int)
    for u, v in gen.PATHS:
        past, notes = gen.history(rng, wires, u)
        s = fast.init(gen.prior(net, k, past, notes), pair)
        for mode in (u, v, np.where(np.arange(16) < 8, v, u), u):
            dev, obs, event, x, cue, args, plain = gen.batch(system, rng, mode)
            p = fast.scan(s, gen.evidence(net, k, event, obs), pair, eps)[0]
            a = gen.signed(p, rho, cue.numpy())
            y, live, backup = circuit(args, a, net, event, eps)
            assert backup.untyped_storage().nbytes() == len(a) * 12 * 8
            pred = gen.fit.a.replay(base, x, y) @ head
            errors.append(float(abs(pred - plain @ head).max()))
            assert torch.equal(pred.sign(), (plain @ head).sign())
            coeff, mass = route.recover(live, args)
            direct, trust = route.external(net, event, a, args, eps)
            assert np.array_equal(coeff, direct) and np.array_equal(mass, trust)
            j = route.choose(net, event, dev, route.full(coeff))
            rec = z.execute(dev, event, j)
            assert np.array_equal(
                b.decode(net, rec, route.full(route.recover(live, args)[0])),
                b.decode(net, rec, route.full(direct)),
            )
            fixed = restore(live, args[0][:, 7], backup)
            clean = route.unroll(m.f.prefix(args)[0], args, 7)
            errors.append(float((fixed - clean).abs().max()))
            nextargs = gen.batch(system, rng, u)[5]
            target = follow(clean, nextargs)
            errors.append(float((target - follow(fixed, nextargs)).abs().max()))
            leaks += (
                ((target - follow(live, nextargs)).abs().amax((2, 3)) > 1.0e-10)
                .sum(0)
                .numpy()
            )
            s = fast.scan(s, gen.evidence(net, k, rec, obs), pair, eps)[1]
    assert max(errors) < 1.0e-10
    return {
        "error": max(errors),
        "leak": leaks.tolist(),
        "space": backup.untyped_storage().nbytes() // len(a),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
