"""Read-only successor queries on an unseen synthetic vocabulary."""

import json

import numpy as np
import rtm_repair_memodaydory_mosscoastowl as g
from rtm_repair_memodaydory_mosscoastowl import a, c, d, e, f, q

SEEDS = range(161701001, 161701005)


def gather(order, code):
    return order[np.arange(len(order)), code]


def perm(rng, n, size):
    return rng.random((n, size)).argsort(1)


class Schema:
    def __init__(self, rng, w, reset):
        self.size = n = w.size
        m = len(w.answer)
        names = perm(rng, m, n)
        live = perm(rng, m, n) if reset else names
        self._next = np.take_along_axis(np.roll(names, -1, axis=1), names.argsort(1), 1)
        self.random = rng.integers(n, size=(m, n - 1))
        self.calls = 0
        w.obs = (w.obs[0], gather(names, w.obs[1]), gather(names, w.obs[2]))
        w.x = w.x._replace(left=gather(live, w.x.left), right=gather(live, w.x.right))
        w.answer = gather(live, w.answer)

    def next(self, value):
        self.calls += value.size
        return gather(self._next, value)

    def walk(self):
        seq = [np.zeros(len(self.random), int)]
        for _ in range(self.size - 1):
            seq.append(self.next(seq[-1]))
        return np.column_stack(seq)

    def scatter(self):
        n = self.size
        adj = np.full_like(self._next, -1)
        for j in self.random.T:
            adj[np.arange(len(j)), j] = self.next(j)
        missing = adj < 0
        ok = missing.sum(1) == 1
        last = n * (n - 1) // 2 - np.maximum(adj, 0).sum(1)
        adj[~ok] = np.roll(np.arange(n), -1)
        idx = np.flatnonzero(ok)
        adj[idx, missing[idx].argmax(1)] = last[idx]
        seq = [np.zeros(len(ok), int)]
        for _ in range(n - 1):
            seq.append(gather(adj, seq[-1]))
        return np.column_stack(seq), ok


def anonymous(kernel, x, n, u, prior):
    L = np.arange(n) == x.left[:, None]
    R = np.arange(n) == x.right[:, None]
    p = np.trace(kernel)
    same = kernel[0, 0] / p
    hit = (kernel[0, 1:].sum() + kernel[1:, 0].sum()) / (1 - p)
    eq = np.where(L, same, (1 - same) / (n - 1))
    diff = np.where(
        L,
        prior * kernel[0, 1:].sum() / (1 - p)
        + (1 - prior) * kernel[1:, 0].sum() / (1 - p),
        np.where(
            R,
            prior * kernel[1:, 0].sum() / (1 - p)
            + (1 - prior) * kernel[0, 1:].sum() / (1 - p),
            (1 - hit) / (n - 2),
        ),
    )
    tool = np.where((x.left == x.right)[:, None], eq, diff)
    gen = np.where(x.mode[:, None], R, L)
    return u[:, None] * tool + (1 - u[:, None]) * gen


def trial(seed, k, trained, n=2048):
    kind, base, m = trained
    rng = np.random.default_rng(seed)
    size = d.SIZE[k % 4]
    t = c.Session(rng, n, 0)
    w = d.World(rng, n, size, d.law(5))
    schema = Schema(rng, w, k >= 4)
    order = schema.walk()
    other, ok = schema.scatter()
    np.testing.assert_array_equal(order[ok], other[ok])
    assert schema.calls == 4 * n * (size - 1)
    log = w.record()
    cp = c.posterior(kind.rate, t.past.run("flip"))
    u = c.u(t, kind, cp)
    inv = order.argsort(1)
    aligned = q.Log(
        log.mode,
        gather(inv, log.left),
        gather(inv, log.right),
        log.side,
        gather(inv, log.request),
        gather(inv, log.reply),
    )
    x = w.x._replace(left=gather(inv, w.x.left), right=gather(inv, w.x.right))
    p = e.belief(base, e.kernel(base, size), x, aligned)
    vals = d.rows(e.kernel(m, size), x)
    unseen = vals.sum((1, 2)) == 0
    mask = np.flatnonzero(~unseen)
    gen = np.arange(size) == g.general(x)[:, None]

    def choose(v, prob, func):
        blind = anonymous(m.kernel, w.x, size, v, prob[:, None])
        z = blind.copy()
        trained = func(vals[mask], gen[mask], prob[mask], v[mask])
        z[mask] = np.take_along_axis(trained, inv[mask], 1)
        return z, blind

    z, _ = choose(u, p, g.internal)
    # Without an ordering, history can use equality and response only.
    prior = (1 + q.margin(q.Model(base.low, base.high, base.switch), log, w.x)) / 2
    blind = anonymous(m.kernel, w.x, size, u, prior[:, None])
    direct = choose(u, p, g.dense)[0]
    err = max(float(abs(z - direct).max()), float(abs(blind.sum(1) - 1).max()))
    assert err < 2.0e-12
    pred = {
        "memory": d.vote(z),
        "direct": d.vote(direct),
        "blind": d.vote(blind),
        "random": d.vote(np.where(ok[:, None], z, blind)),
        "remove": d.vote(choose(u, np.full_like(p, 0.5), g.internal)[0]),
        "no_type": d.vote(choose(c.u(t, kind, 0.5), p, g.internal)[0]),
    }
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    assert w.calls == 16 * n and t.past.calls == 16 * n
    return a.report(
        t.target(w),
        t._type,
        pred,
        error=err,
        tied=int(ok.sum()),
        conflict=int(unseen.sum()),
        changed=int((pred["memory"] != pred["blind"]).sum()),
    )


def batch(seed):
    kind = c.fit(seed)
    base, m, _ = f.train(seed, 1)
    return [kind.rate, [trial(seed + 100 * k, k, (kind, base, m)) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
