"""Route a learned three-term message through a tiny Dory, with deferred partner access."""

import json

import numpy as np
import rtm_repair_memodaydory_ribbonbird as b
import rtm_repair_memodaydory_turquoisejay as h
import torch
from rtm_repair_memodaydory_redwingfinch import D, vec
from rtm_repair_memodaydory_sunmartin import K, g, sample

SEEDS = range(48701001, 48701003)
TRAIN = (
    (0.72, 0.62, (3, 1, 2)),
    (0.85, 0.82, (2, 3, 1)),
    (0.65, 0.8, (1, 4, 3)),
    (0.9, 0.6, (1, 1, 4)),
)
MODES = ("freeze", "alternate")


def tables(f):
    pi, l, m = f
    l = l[h.REP]
    m = m[h.REP]
    z = (l * pi) @ l.T
    pair = (m * pi)[:, None, :] * l[None, :, :] / z[:, :, None]
    own = (m * pi) / (l @ pi)[:, None]
    return pair, own


def tools(ids):
    x = torch.zeros(len(ids), 9, 8, dtype=D)
    x[:, :6, 0] = vec(g.R[h.REP[ids]])
    x[:, :6, 1] = torch.arange(6, dtype=D) / 5
    x[:, 6, 2] = 1
    x[:, 8, 7] = 1
    return x


def general(rng, n):
    a = rng.uniform(-1, 1, (n, 7))
    i = rng.integers(2, size=n)
    x = torch.zeros(n, 9, 8, dtype=D)
    x[:, :6, 4] = vec(a[:, :6])
    x[:, 0, 5] = 1
    x[:, 3, 6] = 1
    x[:, 8, 4] = vec(a[:, 6])
    x[:, 8, 5] = vec(1 - i)
    x[:, 8, 6] = vec(i)
    x[:, 8, 7] = 1
    return x, vec(g.sign(a[np.arange(n), 3 * i] - a[:, 6]))


def dataset(rng):
    data = []
    for law in TRAIN:
        f = h.learn(g.generate(rng, law, 2048)[0])
        pair, _ = tables(f)
        obs, y = sample(rng, law, 512)
        rows = np.arange(len(y))
        i = rng.integers(2, size=len(y))
        ids = K[g.encode(obs)]
        a = ids[rows, i]
        c = ids[rows, 1 - i]
        data.append((tools(a), vec(pair[a, c]), vec(y[rows, i] * obs[rows, i, 0])))
    return tuple(torch.cat(col, 0) for col in zip(*data, strict=True))


def train(seed, idx, basic, data, mode):
    net, head, theta, main, init, second = b.init(seed)
    write = init[:3].repeat(1, 2) * 3
    read = second[:, 0].clone()
    params = main + [write, read]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    for task, j in b.order(mode):
        opt.zero_grad(set_to_none=True)
        if task and j == 0 and mode == "freeze":
            for p in main:
                p.requires_grad_(False)
        net.w[b.n.K] = b.expand(theta)
        ids = idx[task, j]
        if task:
            x, z, y = data
            v = b.forward(net, x[ids], 1, z[ids] @ write) @ read
            loss = b.losses(v, y[ids])
        else:
            x, y = basic
            loss = b.losses(b.forward(net, x[ids]) @ head, y[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for p in params:
        p.requires_grad_(False)
    net.w[b.n.K] = b.expand(theta)
    return net, head, write, read


def fit_control(model, data):
    x, z, y = data

    def ridge(a):
        return torch.linalg.solve(
            a.T @ a + 0.1 * torch.eye(a.shape[1], dtype=D), a.T @ y
        )

    return ridge(z), ridge(torch.cat((b.forward(model[0], x), z), 1))


def compile_route(labels):
    tree = {}

    def build(i, mask, key):
        ids = [j for j in range(32) if j & mask == key]
        if all(labels[i, j] == labels[i, ids[0]] for j in ids):
            tree[i, mask, key] = (0, ids[0])
            return
        bit = next(b for b in h.BITS if not mask & b)
        tree[i, mask, key] = (bit, -1)
        build(i, mask | bit, key)
        build(i, mask | bit, key | bit)

    for i in range(32):
        build(i, 0, 0)
    return tree


def route(tree, i, partner):
    mask = key = 0
    seen = {}
    while True:
        step, representative = tree[i, mask, key]
        if not step:
            return representative, len(seen)
        pos = 5 - step.bit_length()
        for j in (pos, pos + 1):
            if j not in seen:
                seen[j] = partner[j]
        if seen[pos] != seen[pos + 1]:
            key |= step
        mask |= step


def audit(net, x, z, write, read, t):
    def state(a):
        return b.forward(net, x, 1, a @ write)

    full = state(z)
    y = g.sign((full @ read).numpy().reshape(32, 32))
    tree = compile_route(y)
    paths = np.array([[route(tree, i, g.R[j]) for j in h.REP] for i in range(32)])
    ix = np.arange(32)[:, None] * 32 + paths[:, :, 0]
    pred = state(z[ix.ravel()])
    spoken = g.sign((pred @ read).numpy().reshape(32, 32))
    assert np.array_equal(spoken, y)
    # Restore any deferred scores and states before they are used again.
    restored = state(z)
    assert torch.equal(full, restored)
    p = t[0][np.ix_(h.REP, h.REP)] * 4
    diff = (pred != full).any(1).numpy().reshape(32, 32)
    counts = paths[:, :, 1]
    # Every possible single-report correction, withdrawal, and reapplication.
    changes = []
    for j in range(6):
        flipped = K[h.REP ^ (1 << j)]
        assert np.array_equal(flipped[flipped], np.arange(32))
        new = spoken[:, flipped]
        assert np.array_equal(new, y[:, flipped]) and np.array_equal(new[:, flipped], y)
        assert np.array_equal(new[:, flipped][:, flipped], new)
        changes.append(int((new != spoken).sum()))
    return y, {
        "nodes": len(tree),
        "skip": float(p[counts == 0].sum()),
        "reads": float((p * counts).sum()),
        "rebuild": float(p[diff].sum()),
        "changed": changes,
    }


def expand(y):
    return g.R[:, :1] * y[np.ix_(K, K)]


def evaluate(rng, law, models, coefs):
    f = h.learn(g.generate(rng, law, 2048)[0])
    pair, own = tables(f)
    z = vec(pair.reshape(-1, 3))
    x = tools(np.repeat(np.arange(32), 32))
    t = g.truth(law)
    ref = g.sign(g.matrix(f))
    arms = {"filter": ref, "own": g.sign(g.solo(f)), "oracle": g.sign(t[1])}
    audits = {}
    for name, (net, _, write, read) in models.items():
        out, checks = audit(net, x, z, write, read, t)
        arms[name] = expand(out)
        audits[name] = checks

        def pred(a):
            return expand(g.sign(a.numpy().reshape(32, 32)))

        base = b.forward(net, x)
        arms[name + "_off"] = pred(base @ read)
        arms[name + "_neg"] = pred(b.forward(net, x, 1, -z @ write) @ read)
        first = vec(np.repeat(own, 32, axis=0))
        arms[name + "_self"] = pred(b.forward(net, x, 1, first @ write) @ read)
        if name == "freeze":
            arms["linear"] = pred(z @ coefs[0])
            arms["output"] = pred(torch.cat([base, z], 1) @ coefs[1])
    return {"arms": {k: g.grade(t, y, ref) for k, y in arms.items()}, "audit": audits}


def trial(seed):
    rng = np.random.default_rng(seed)
    data = dataset(rng)
    basic = general(rng, 2048)
    idx = torch.randint(
        len(data[0]), (2, 128, 64), generator=torch.Generator().manual_seed(seed + 2000)
    )
    models = {k: train(seed, idx, basic, data, k) for k in MODES}
    ctrl = fit_control(models["freeze"], data)
    test, y = general(rng, 1024)

    def correct(net, w):
        return int((torch.sign(b.forward(net, test) @ w) == y).sum())

    pre = {k: correct(a, w) for k, (a, w, _, _) in models.items()}
    env = [evaluate(rng, law, models, ctrl) for law in g.WORLDS]
    assert pre == {k: correct(a, w) for k, (a, w, _, _) in models.items()}
    deleted = {
        k: [
            [
                sum(
                    e["arms"][k][j] - e["arms"]["filter"][j]
                    for i, e in enumerate(env)
                    if i != o
                )
                / 3
                for o in range(4)
            ]
            for j in (0, 1)
        ]
        for k in MODES
    }
    return {"seed": seed, "env": env, "general": pre, "deleted": deleted}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
