"""A separable four-coordinate memory carried beside an unmodified Dory stack."""

import json

import numpy as np
import rtm_repair_memodaydory_paleharrier as j
import rtm_repair_memodaydory_shadowchat as s
import torch

e, f, d, h, c = s.e, s.f, s.d, s.h, s.c
SEEDS = range(89301001, 89301005)


def fit(seed, rng):
    net, head = j.fit(seed, rng)
    x, y = j.queries(rng, 2048)
    heads = []
    for pos in range(3):
        x = net.layer(x, pos)
        u = x[:, -1]
        heads.append(
            torch.linalg.solve(
                u.T @ u + 1.0e-6 * torch.eye(8, dtype=u.dtype), u.T @ y[:, :4]
            )
        )
    return net, head, heads


def inputs(rng, g):
    x, y = j.queries(rng, len(g))
    x[:, -1, :4] = x[:, -1, :4].abs() * j.vec(g)
    y[:, :4] = j.vec(g)
    return x, y


def bridge(system, x, belief, t, target, position):
    net, head, heads = system
    mem = None
    score = None
    for idx in range(3):
        if mem is not None and score is None:
            score = s.product(t, target, mem)
        x = net.layer(x, idx)
        if idx == position:
            mem = (x[:, -1] @ heads[idx]).sign().numpy() * belief
    return x[:, -1] @ head, mem, score


def states(system, x):
    net, head, heads = system
    out = []
    for idx in range(3):
        x = net.layer(x, idx)
        out.append((x[:, -1] @ heads[idx]).sign().numpy())
    return x[:, -1] @ head, out


def assess(rng, m, rho, k, system, a, b):
    r, g, cut = e.ledger(rng, a, b)
    w = s.trust(m, k, r, g)
    dev, obs = e.draw(rng, 128, b)
    rec = e.log(rng, dev)
    t = e.posterior(m, rec)[1]
    target = m.target[e.FLIP]
    x, y = inputs(rng, obs)
    base, decoded = states(system, x)
    value = rho * (w @ f.R)
    general, mem, score = bridge(system, x, value, t, target, 1)
    first, _, early = bridge(system, x, value, t, target, 0)
    assert torch.equal(base, general) and torch.equal(first, general)
    assert torch.equal(j.forward(system[0], x) @ system[1], general)

    def direct(z):
        return s.product(t, target, z)

    scores = {
        "bridge": score,
        "early": early,
        "late": direct(value * decoded[2]),
        "external": direct(value * decoded[1]),
        "raw": direct(value * obs),
        "exact": s.joint(t, target, obs, s.table(k, w)),
        "remove": t @ target,
        "reverse": direct(-mem),
        "swap": direct(decoded[1] * np.roll(value, 1)),
    }
    assert np.array_equal(scores["external"], score)
    ids = np.flatnonzero(r.z)
    edited = r.z.copy()
    if len(ids):
        edited[ids[-1]] = c.CANCEL
    removed = r._replace(z=edited)

    def rebuild(record):
        w = s.trust(m, k, record, g)
        out, new, ans = bridge(system, x, rho * (w @ f.R), t, target, 1)
        assert torch.equal(out, general)
        return w, new, ans

    other = rebuild(removed)
    restored = rebuild(r)
    repeated = rebuild(removed)
    for u, v in zip((w, mem, score) + other, restored + repeated, strict=True):
        assert np.array_equal(u, v)

    def pred(z):
        return c.take(z, dev.task) >= 0

    return {
        "scores": h.grade(dev, scores, "remove"),
        "general": int((general.sign() == y).sum()),
        "revised": int((pred(score) != pred(other[2])).sum()),
        "cut": cut,
        "decode": [int((u != obs).sum()) for u in decoded],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system = fit(seed, rng)
    m, rho = e.train(rng)
    k = f.kernel(rho)
    wires = f.links(rng)
    return [assess(rng, m, rho, k, system, wires[i], wires[j]) for i, j in h.PATHS]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report([trial(seed) for seed in seeds], seeds, "bridge", 128)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
