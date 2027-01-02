"""Only completed probe blocks may change a later layer's relation read."""

import json

import numpy as np
import rtm_repair_memodaydory_prairiepipit as world
import torch

core, model, e, g, b, z, law = (
    world.core,
    world.model,
    world.e,
    world.g,
    world.b,
    world.z,
    world.law,
)
w, last, gate = model.w, model.last, e.gate
SEEDS = range(123501001, 123501005)
GRID = np.arange(5) / 4


def representation(base, head, x):
    u = base.layer(x, 0)
    v = base.layer(u, 1)
    maps = last.compile_maps(base, head)
    args, tail = last.project(base, v, maps)
    state = last.advance(v.new_zeros((len(x), 4, 3, 2)), args)
    y = w.read(state, args[0])
    signs = (last.out(base, v, tail, state, args[0]) @ head).sign()
    return u[:, -1].clone(), v[:, -1].clone(), y.numpy(), signs, state, args[0]


def carry(trace, probs, rec):
    if np.any(abs(rec.z) > 1):
        raise ValueError("pending probe")
    ix = np.arange(len(rec.z)), rec.z.astype(int) + 1
    u, r = probs.transpose(1, 0, 2)
    log = np.log(r[ix]) - np.log(u[ix])
    block = np.array(
        [
            log.mean(),
            (rec.z == 0).mean(),
            (rec.z * (r[:, 2] - r[:, 0]) < 0).mean(),
            (log < 0).mean(),
        ]
    )
    return np.r_[block, 0.75 * trace[4:] + 0.25 * block]


def offset(trace, par):
    return (trace - par["origin"]) / par["spread"]


def inject(s, q, trace, par):
    norm = q.square().sum(-1, keepdim=True)
    if torch.any(norm < 1.0e-14):
        raise ValueError("degenerate query")
    vec = torch.as_tensor(
        np.asarray(par["unit"]) * offset(trace, par), dtype=s.dtype
    ).reshape(-1, 4, 2)
    delta = w.outer(q / norm, vec * np.sqrt(3.0))
    return w.read(s + delta, q).numpy().reshape(len(s), 8)


def features(p, y, par):
    return np.column_stack(
        (np.ones(len(p)), p.max(1), (y - par["center"]) / par["unit"])
    )


def conf(p, h, y, par):
    return gate.sigmoid(gate.logit(h) + features(p, y, par) @ par["params"])


def choose(c, par):
    return np.where(c >= par["cut"], c, 0.0)


def train(system, D, rng, rate):
    par, seq = world.train(system, D, rng, rate, True)
    net, rho, k = system[3:6]
    pre = core.setup(net)
    samples = []
    observations = []
    for old, _, batches in seq:
        ctx = law.start(old, par)
        trace = np.zeros(8)
        for dev, obs, ev, like in batches:
            p, h, _, a = law.advance(ctx, g.evidence(net, k, ev, obs), par)
            samples.append(
                (p, h, a, gate.ratio(p, like, par), np.broadcast_to(trace, (len(p), 8)))
            )
            observations.append(obs)
            tab = e.live.predict(p, rho, obs, par, True)
            forecast = world.forecast(pre, core.prepare(pre, ev), tab, ev, ev.j)
            rec = z.execute(dev, ev, ev.j)
            trace = carry(trace, forecast, rec)
            ctx = law.advance(ctx, like, par)[2]
    p, h, a, d, t = map(np.concatenate, zip(*samples))
    x, _ = g.l.extended(rng, np.vstack(observations), 8)
    y = representation(system[0], system[1], x)[2].reshape(len(p), 8)
    assert len(seq) == 24 and len(p) % 24 == 0
    n = len(p) * 3 // 4
    par.update(
        origin=t[:n].mean(0).tolist(),
        spread=np.maximum(0.01, t[:n].std(0)).tolist(),
        center=y[:n].mean(0).tolist(),
        unit=np.maximum(1.0e-6, y[:n].std(0)).tolist(),
    )
    inp = y + par["unit"] * offset(t, par)
    par["params"] = gate.regress(features(p, inp, par)[:n], h[:n], a[:n], d[:n])
    c = conf(p[n:], h[n:], inp[n:], par)
    losses = [gate.loss(np.where(c >= v, c, 0), a[n:], d[n:]).mean() for v in GRID]
    par["cut"] = float(GRID[np.argmin(losses)])
    return par


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = e.live.prepare(seed, rng)
    base, head, _, net, rho, k, wires = system
    par = train(system, D, rng, rate)
    pre = core.setup(net)
    counts = np.zeros(6, int)
    errors = np.zeros(2)
    losses = np.zeros(4)
    for path in world.paths():
        old, notes, blocks = world.draw(rng, wires, path, rate, False)
        ctx = law.start(g.evidence(net, k, old, notes), par)
        trace = np.zeros(8)
        for dev, obs, ev, x, _, _ in blocks:
            p, h, _, a = law.advance(ctx, g.evidence(net, k, ev, obs), par)
            _, _, y, _, s, q = representation(base, head, x)
            y = y.reshape(len(p), 8)
            v = inject(s, q, trace, par)
            ref = y + par["unit"] * offset(trace, par)
            c = conf(p, h, v, par)
            c0 = conf(p, h, y, par)
            errors = np.maximum(
                errors, [abs(v - ref).max(), abs(c - conf(p, h, ref, par)).max()]
            )
            probs = world.forecast(
                pre,
                core.prepare(pre, ev),
                e.live.predict(p, rho, obs, par, True),
                ev,
                ev.j,
            )
            rec = z.execute(dev, ev, ev.j)
            like = g.evidence(net, k, rec, obs)
            d = gate.ratio(p, like, par)
            losses += [gate.loss(u, a, d).sum() for u in (c, h, c0, np.zeros_like(h))]
            counts += [
                len(p),
                int((abs(c - c0) > 1.0e-10).sum()),
                int((choose(c, par) == 0).sum()),
                int(((choose(c, par) == 0) != (choose(c0, par) == 0)).sum()),
                int((c < h).sum()),
                int((c > h).sum()),
            ]
            trace = carry(trace, probs, rec)
            ctx = law.advance(ctx, like, par)[2]
    assert max(errors) < 1.0e-10
    return {
        "counts": counts.tolist(),
        "error": errors.tolist(),
        "loss": losses.tolist(),
        "cut": par["cut"],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, world.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
