"""Branch a learned final row from a shared streaming Dory prefix."""

import json

import numpy as np
import rtm_repair_memodaydory_coastkite as core
import rtm_repair_memodaydory_reedfinch as r
import rtm_repair_memodaydory_violetrail as h
import torch

e, d, c = h.e, h.d, h.c
vec = core.v.vec
SEEDS = range(82701001, 82701004)
MODES = ("branch", "linear", "deep")


def shared(net, x):
    a = net.layer(net.layer(x, 0), 1)
    memory = r.common(net, a, 8)
    general = r.step(net, a[:, -1], memory, True)[0]
    return (*memory, a[:, -1], general)


def features(sys, rng, dev):
    net, _head, model, k = sys
    q, changed = c.command(dev, 0.6)
    s = d.posterior(model, dev.history)
    p = h.plan(model, k, dev, s, changed)
    i, y, j, z, due = e.execute(dev, p, q)
    row = h.one(h.build(model, s, i, j, due), z)
    old = c.take(s @ model.target, q)
    target = c.take(h.read(row, y), q)
    edited = c.take(h.read(row, -y), q)
    x, y0 = core.v.c.general(rng, len(q))
    return (
        (*shared(net, x), vec(old), vec(target - old)),
        vec(target),
        vec(edited - old),
        x,
        y0,
        q,
    )


def init(rng):
    return [vec(rng.normal(0, 0.12, size=shape)) for shape in ((4, 8), (4, 8), (8, 4))]


def predict(net, pack, p, mode):
    state, window, at, base, prior, delta = pack
    write = prior @ p[0] + delta @ p[1]
    if mode == "branch":
        value = r.step(net, at + write, (state, window), True)[0] - base
    elif mode == "forward":
        value = r.step(net, at + write, (state, window))[0] - base
    elif mode == "output":
        value = base + write - base
    elif mode == "deep":
        value = torch.tanh(write)
    else:
        assert mode == "linear"
        value = write
    return value @ p[2]


def learn(net, pack, target, initial, batches, key):
    p = [w.clone().requires_grad_() for w in initial]
    opt = torch.optim.Adam(p, lr=0.025)
    for ix in batches:
        opt.zero_grad(set_to_none=True)
        pred = predict(net, [v[ix] for v in pack], p, key)
        loss = (pred - target[ix]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [w.detach() for w in p]


def foundation(seed, rng):
    model = d.train(rng)
    net, _, _, _, main = core.foundation(seed, rng, 128)
    return (net, main[0], model, e.kernel(model)), main


def training(sys, rng):
    rows = [features(sys, rng, c.draw(rng, 128, i)) for i in (0, 1, 2, 5)]
    pack = tuple(torch.cat(items) for items in zip(*(v[0] for v in rows), strict=True))
    return (
        pack,
        torch.cat([v[1] for v in rows]),
        init(rng),
        torch.tensor(rng.integers(512, size=(128, 64))),
    )


def grade(dev, q, table, ref="exact"):
    values = {k: np.repeat(v.numpy(), 3, axis=1) for k, v in table.items()}
    return c.grade(dev, q, values, ref)


def assess(sys, bank, rng, dev):
    net, head, _, _ = sys
    pack, target, edited, x, y0, q = features(sys, rng, dev)
    state, window, at, base, u, v = pack
    keep = [w.clone() for w in pack[:4]]
    out = {k: predict(net, pack, p, k) for k, p in bank.items()}
    p = bank["branch"]
    write = u @ p[0] + v @ p[1]
    out["forward"] = predict(net, pack, p, "forward")
    # Reuse the same general cache for an external read without committing the new row.
    out["external"] = (
        r.step(net, at + write, (state, window), read=True)[0] - base
    ) @ p[2]
    raw = core.v.b.forward(net, x)
    native = core.v.b.forward(net, x, 2, write)
    out["full"] = (native - raw) @ p[2]
    a = net.layer(net.layer(x, 0), 1)
    out["last"] = (
        net.layer(torch.cat((a[:, :8], (at + write)[:, None]), 1), 2)[:, -1] - raw
    ) @ p[2]
    out["exact"] = target
    out["prior"] = u
    out["output"] = predict(net, pack, bank["linear"], "output")
    out["remove"] = predict(net, (*pack[:4], 0 * u, 0 * v), p, "branch")
    out["negative"] = predict(net, (*pack[:4], -u, -v), p, "branch")
    out["swap"] = predict(net, (*pack[:4], u.roll(1, 0), v.roll(1, 0)), p, "branch")
    altered = predict(net, (*pack[:5], edited), p, "branch")
    assert torch.equal(out["branch"], predict(net, pack, p, "branch"))
    assert torch.equal(altered, predict(net, (*pack[:5], edited), p, "branch"))
    assert all(torch.equal(a, b) for a, b in zip(pack[:4], keep, strict=True))
    assert torch.equal(out["external"], out["branch"])
    errs = [
        float(abs(a - b).max())
        for a, b in [
            (base, raw),
            (out["output"], out["linear"]),
            *((out[k], out["branch"]) for k in ("full", "last", "forward")),
        ]
    ]
    assert max(errs) < 1.0e-9
    assert torch.equal((raw @ head).sign(), (base @ head).sign())
    return {
        "scores": grade(dev, q, out),
        "errors": errs,
        "general": int(((base @ head).sign() == y0).sum()),
        "storage": [v[0].numel() for v in pack[:4]],
        "edited": int((altered.sign() != out["branch"].sign()).sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    sys, main = foundation(seed, rng)
    pack, target, p, batches = training(sys, rng)
    bank = {key: learn(sys[0], pack, target, p, batches, key) for key in MODES}
    env = [assess(sys, bank, rng, c.draw(rng, 96, i)) for i in range(8)]
    return {"env": env, "held": core.check(sys[0], main)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
