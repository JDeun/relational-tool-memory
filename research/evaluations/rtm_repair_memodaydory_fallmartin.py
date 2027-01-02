"""Train routing inside a fresh three-layer surrogate on a complete teacher table."""

import json
from itertools import permutations, product

import numpy as np
import torch
from rtm_repair_memodaydory_eartheagle import STEPS, b, c, setup, vec
from torch.nn.functional import cross_entropy

SEEDS = range(52401001, 52401003)
A = np.arange(3)
PERMS = list(permutations(range(3)))
LAWS = ((0.5, 0.8), (0.6, 0.9), (0.4, 0.75), (0.5, 0.7))


def contexts(net):
    x = vec(np.zeros((3, 9, 8)))
    x[:, -1, :3] = vec(np.eye(3))
    x[:, -1, 7] = 1
    first = net.layer(x, 0)
    w = torch.linalg.pinv(first[:, -1]) @ vec(np.eye(3))
    key = (first[:, -1] @ w).argmax(1)
    assert torch.equal(key, torch.arange(3))
    return first, key


def write(x, o):
    return torch.cat((x[:, :-1], x[:, -1:] + o[:, None]), 1)


def stage(net, mode, m, z, j, index, bit, sign=1):
    w, read = m[2 * j : 2 * j + 2]
    offset = w[index] * (2 * bit[:, None] - 1) * sign
    if mode == "hidden":
        z = write(z, offset)
    z = net.layer(z, j + 1)
    q = z[:, -1]
    if mode == "output":
        q = q + offset
    return z, q @ read


def teach(net, first, mode, init):
    m = [v.clone().requires_grad_() for v in init]
    opt = torch.optim.Adam(m, lr=0.055)
    i, u, v = torch.tensor(list(product(range(3), range(2), range(2)))).T
    j = (i + 1) % 3
    next_action = torch.where(u == 1, i, j + 3)
    decision = torch.where(v == 1, j, (j + 1) % 3)
    cont = u == 0
    for _ in range(128):
        opt.zero_grad(set_to_none=True)
        z, y = stage(net, mode, m, first[i], 0, i, u)
        _, out = stage(net, mode, m, z[cont], 1, j[cont], v[cont])
        loss = cross_entropy(y, next_action) + cross_entropy(out, decision[cont])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m, 1)
        opt.step()
    return [x.detach() for x in m]


def get_policy(net, x, key, mode, m, sign=1):
    i, u = torch.tensor(list(product(range(3), range(2)))).T
    z, y = stage(net, mode, m, x[i], 0, key[i], u, sign)
    branch = y.argmax(1)
    table = {}
    for row, k in enumerate(branch.tolist()):
        q, r = int(i[row]), int(u[row])
        if k < 3:
            table[q, r] = (None, k)
            continue
        a = k - 3
        _, dec = stage(
            net,
            mode,
            m,
            z[row : row + 1].repeat(2, 1, 1),
            1,
            torch.full((2,), a),
            torch.arange(2),
            sign,
        )
        table[q, r] = (a, tuple(dec.argmax(1).tolist()))
    return table


DIRECT = {
    (q, y): ((None, q) if y else ((q + 1) % 3, ((q + 2) % 3, (q + 1) % 3)))
    for q in range(3)
    for y in (0, 1)
}


def fit(rng, w, n):
    x = np.zeros((3, 3))
    for j, cause in product(range(3), repeat=2):
        x[j, cause] = np.count_nonzero((rng.random(n) < 0.8) == (w[j] == cause))
    return max(PERMS, key=lambda p: sum(x[j, p[j]] for j in range(3)))


def assess(table, w, p, law):
    prior, sens = law

    def read(k, t):
        v = sens if w[p.index(k)] == t else 1 - sens
        return 1 - v, v

    hit = reads = mass = 0.0
    for q, t in product(range(3), repeat=2):
        m = (prior if q == t else (1 - prior) / 2) / 3
        for u, l in enumerate(read(q, t)):
            a, d = table[q, u]
            mass += m * l
            reads += m * l * (1 + (a is not None))
            if a is None:
                hit += m * l * (d == t)
            else:
                hit += (
                    m
                    * l
                    * sum(v * (k == t) for k, v in zip(d, read(a, t), strict=True))
                )
    assert abs(mass - 1) < 1e-10
    return np.round([(1 + 2 * hit) / 3, hit, reads, reads + 1], 12).tolist()


def trial(seed):
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed + 6000)
    idx = torch.randint(2048, (STEPS, 64), generator=g)
    net, head, _, _ = setup(seed, idx, c.general(rng, 2048))
    xx, yy = c.general(rng, 1024)
    before = b.forward(net, xx) @ head
    x, key = contexts(net)
    init = [
        torch.randn(shape, generator=g, dtype=x.dtype) * 0.15
        for shape in ((3, 8), (8, 6), (3, 8), (8, 3))
    ]
    policies = {"direct": DIRECT}
    for mode in ("hidden", "output", "base"):
        m = teach(net, x, mode, init)
        policies[mode] = get_policy(net, x, key, mode, m)
        if mode == "hidden":
            for tag, s in (("off", 0), ("reverse", -1)):
                policies[tag] = get_policy(net, x, key, mode, m, s)
            policies["forget"] = policies["swap"] = policies["hidden"]
    out = []
    for n in (3, 9):
        for _ in range(12):
            w = tuple(rng.permutation(3).tolist())
            p = fit(rng, w, n)

            def binding(k, p=p):
                if k == "forget":
                    return (0, 1, 2)
                if k == "swap":
                    return p[1:] + p[:1]
                return p

            arms = {
                k: [assess(t, w, binding(k), a) for a in LAWS]
                for k, t in policies.items()
            }
            out.append({"n": n, "fit": w == p, "arms": arms})
    assert torch.equal(before, b.forward(net, xx) @ head)
    return {
        "seed": seed,
        "general": int((before.sign() == yy).sum()),
        "mismatch": {
            k: sum(t[i] != DIRECT[i] for i in DIRECT) for k, t in policies.items()
        },
        "env": out,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
