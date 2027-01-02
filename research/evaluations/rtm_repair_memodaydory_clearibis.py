"""Read the general row for trust, then resume the unmodified recurrence."""

import json

import numpy as np
import rtm_repair_memodaydory_autumnheron as gate
import torch

delta, core, data, layer, g, b, z, live, law = (
    gate.delta,
    gate.core,
    gate.data,
    gate.layer,
    gate.g,
    gate.b,
    gate.z,
    gate.live,
    gate.law,
)
w, last = delta.w, delta.last
SEEDS = range(122101001, 122101005)


def representation(base, head, x):
    u = base.layer(x, 0)
    v = base.layer(u, 1)
    maps = last.compile_maps(base, head)
    args, tail = last.project(base, v, maps)
    state = last.advance(v.new_zeros((len(x), 4, 3, 2)), args)
    y = w.read(state, args[0])
    signs = (last.out(base, v, tail, state, args[0]) @ head).sign()
    return u[:, -1].clone(), v[:, -1].clone(), y.numpy(), signs, state


def resume(base, x, future, s):
    joined = torch.cat((x, future), 1)
    v = base.layer(base.layer(joined, 0), 1)

    def follow(*args):
        prepared = g.a.l.prepare(*args)
        tail = layer.old.follow(s, tuple(a[:, 8:] for a in prepared))
        return torch.cat((torch.zeros_like(tail), tail), 1)

    return w.Dory(base.c, base.w, follow).layer(v, 2)[:, 8:].clone()


def cue(v, x, par):
    return np.sign(np.column_stack((v, np.sign(x))) @ par["maps"][3])


class State(delta.State):
    def __init__(self, pre, view, p, h, r, obs, row, rho, par):
        mass, self.q = view
        self.pre = pre
        self.s = np.empty((len(p), 4, 3, 2))
        self.s[:, :, 0] = row
        tab, self.trust = gate.reveal(
            p, h, r, obs, self.s[:, :, 0].reshape(len(p), 8), rho, par, "joint"
        )
        self.write(core.norm(tab * mass))
        self.done = False


def draw(rng, wires, path, rate, shared):
    u, v, t = path
    past, notes = layer.history(rng, wires, u, rate)
    blocks = []
    for m in (u, v, t, u):
        dev, obs = layer.data.draw(rng, wires, m, rate)
        event = data.pressure(g.start(rng, dev), rng)
        x, y = g.l.extended(rng, obs, 8)
        if not blocks:
            prefix = x[:1, :7].clone()
        if shared:
            x[:, :7] = prefix
        future = b.vec(rng.uniform(-1, 1, (len(x), 8, 8)))
        blocks.append((dev, obs, event, x, y, future))
    return past, notes, blocks


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    base, head, _, net, rho, k, wires = system
    par = gate.train(system, D, rng, rate)
    pre = core.setup(net)
    counts = np.zeros(10, int)
    err = 0.0
    for path in data.paths(True):
        old, notes, blocks = draw(rng, wires, path, rate, False)
        ctx = law.start(g.evidence(net, k, old, notes), par)
        for dev, obs, event, x, _, future in blocks:
            p, h, _, r = law.advance(ctx, g.evidence(net, k, event, obs), par)
            _, vec, y, signs, s = representation(base, head, x)
            twin = representation(base, head, g.l.extended(rng, obs, 8)[0])[2]
            inputs = cue(vec.numpy(), x[:, -1, :4].numpy(), par)
            view = core.prepare(pre, event)

            def make(row, pre=pre, view=view, p=p, h=h, r=r, inputs=inputs):
                return State(pre, view, p, h, r, inputs, row, rho, par)

            a, d, e = make(y), make(twin), make(twin)
            j = b.t.choose(event, a.score(dev.task, event))
            j2 = b.t.choose(event, d.score(dev.task, event))
            rec = z.execute(dev, event, j)
            alt = z.execute(dev, event, j2)
            a.update(rec)
            d.update(rec)
            e.update(alt)

            def predicted(c, dev=dev):
                _, side, seen = g.c.query(dev, dev.task)
                return g.c.infer(g.c.take(c.answer().round(12), dev.task), side, seen)

            out = predicted(a)
            joined = torch.cat((x, future), 1)
            ref = base.layer(base.layer(base.layer(joined, 0), 1), 2)
            assert torch.equal(signs, (ref[:, 7] @ head).sign())
            z0 = resume(base, x, future, s)
            fresh = representation(base, head, x)[-1]
            assert torch.equal(s, fresh) and torch.equal(
                z0, resume(base, x, future, fresh)
            )
            err = max(err, float(abs(z0 - ref[:, 8:]).max()))
            bad = resume(base, x, future, torch.from_numpy(a.s))
            counts += [
                len(j),
                int((inputs != obs).sum()),
                int((abs(a.trust - d.trust) > 1.0e-10).sum()),
                int((j != j2).sum()),
                int((abs(a.s[:, :, 0] - d.s[:, :, 0]).max((1, 2)) > 1.0e-10).sum()),
                int((out != predicted(d)).any(-1).sum()),
                int((out != predicted(e)).any(-1).sum()),
                int((abs(bad - z0).amax((1, 2)) > 1.0e-10).sum()),
                int((a.trust > h).sum()),
                int((a.trust < h).sum()),
            ]
            ctx = law.advance(ctx, g.evidence(net, k, rec, obs), par)[2]
    assert err < 1.0e-10, err
    return {"counts": counts.tolist(), "error": err}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
