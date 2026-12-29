"""Price a read-only query using past data and the incoming request before reports."""

import json

import numpy as np
import rtm_repair_memodaydory_stonebranchjay as h
from rtm_repair_memodaydory_mistfordfinch import a, c, d, e, q, r
from rtm_repair_memodaydory_stonebranchjay import b

SEEDS = range(162901001, 162901005)


def before(t, model):
    kind, base, _ = model
    mode = t.x.mode
    dummy = q.Target(mode, mode, mode, False)
    p = e.belief(base, e.kernel(base, t.size), dummy, b.align(t.inv, t.log))
    pc = c.posterior(kind.rate, t.typ)
    return p, c.u(t.task, kind, pc)


def value(model, tab, rate, gamma, mode, p, u, full=False):
    n = len(tab)
    idx = np.arange(n * n)
    x = q.Target(idx * 0, idx // n, idx % n, False)
    stay = d.rows(e.kernel(model[2], n), x)
    keep = 1 - rate
    gen = np.where(mode[:, None], x.right, x.left)[:, :, None] == np.arange(n)

    def mass(tensor):
        v = tensor.reshape(n * n, 2, n)
        z = v[None, :, 1] + p[:, None, None] * (v[None, :, 0] - v[None, :, 1])
        return (
            z * u[:, None, None]
            + (1 - u[:, None, None]) * z.sum(2, keepdims=True) * gen
        )

    def best(t):
        return t.max(2).sum(1) / n

    old, new = mass(stay), mass(tab[0])
    phi = keep[:, None, None] * old
    un = best(phi + rate[:, None, None] * new)
    checked = best(
        phi
        + rate[:, None, None] * (gamma * new + ((1 - gamma) / (n - 1)) * mass(tab[1]))
    )
    for j in range(2, n) if full else [2]:
        checked += (
            rate * (1 - gamma) / (n - 1) * best(mass(tab[j])) * (1 if full else n - 2)
        )
    return un, checked


def plan(model, tab, rate, gamma, mode, p, u):
    vv = []
    for l in range(0, len(u), 256):
        z = slice(l, l + 256)
        vv.append(value(model, tab, rate[z], gamma, mode[z], p[z], u[z]))
    v, w = [np.concatenate(x) for x in zip(*vv)]
    ref = value(model, tab, rate[:16], gamma, mode[:16], p[:16], u[:16], True)
    err = float(abs(ref[1] - w[:16]).max())
    assert err < 2.0e-12 and (w >= v - 2.0e-12).all() and w.max() <= 1 + 2.0e-12
    return np.column_stack([w[::2] * v[1::2], w[1::2] * v[::2]]), err


def select(z, coin):
    x, y = z.reshape(-1, 2).T
    return np.where(abs(x - y) <= 1.0e-12, coin, y > x).astype(int)


def trial(seed, k, model, tab, n=2048):
    size = 6
    gamma = 0.0 if k < 4 else 0.65
    x, y = [(0.5, 0.5), (0.2, 0.8), (0.8, 0.2), (0.3, 0.5)][k % 4]
    actual = np.outer([1 - x, x], [1 - y, y])
    pi = b.independent(r.fit(seed, size, actual, model[2].kernel)["memory"])
    rate = np.tile([pi[1].sum(), pi[:, 1].sum()], n)
    rng = np.random.default_rng(seed)
    t = b.Episode(rng, n, size, actual)
    t.observe()
    query = h.Link(t, rng, gamma, 0.0)
    p, u = before(t, model)
    val, err = plan(model, tab, rate, gamma, t.x.mode, p, u)
    coin = rng.integers(2, size=n)
    choice = select(val, coin)
    arms = {
        "memory": choice,
        "random": coin,
        "uncertain": select(-abs(rate - 0.5), coin),
        "task": select(-abs(u - 0.5), coin),
    }
    answers = {key: query.ask(2 * np.arange(n) + side) for key, side in arms.items()}
    assert query.calls == 4 * n
    features = b.features(t, model)
    np.testing.assert_array_equal(features[1], p)
    np.testing.assert_array_equal(features[3], u)
    raw = b.channels(t.x, t.inv, model[2].kernel, features[0], p, u)
    pred = {"skip": b.answer(b.direct(raw, pi))}
    info = {}
    for key, side in arms.items():
        sel = 2 * np.arange(n) + side
        response = t.order[:, 1].copy()
        response[sel] = answers[key]
        for only in [False, True] if key == "memory" else [False]:
            rows, _ = h.respond(t, model, tab, response, (gamma, 0.0), features, only)
            use = raw.copy()
            use[sel] = rows[sel]
            pred["detect" if only else key] = b.answer(b.direct(use, pi))
        info[key] = [
            int((choice != side).sum()),
            float((val[np.arange(n), choice] - val[np.arange(n), side]).sum()),
        ]
    return t.evaluate(
        pred,
        error=err,
        info=info,
        tied=int((abs(val[:, 0] - val[:, 1]) <= 1e-12).sum()),
        changed=int((pred["memory"] != pred["skip"]).sum()),
        conflict=int((choice != coin).sum()),
    )


def batch(seed):
    model = b.fit(seed)
    tab = h.triples(model[2].kernel, 6)[0]
    return [0, [trial(seed + 100 * k, k, model, tab) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
