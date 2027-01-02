"""Use unlabeled prior pairs for two answers from the current pair."""

import json

import numpy as np
import rtm_repair_memodaydory_pineplainfalcon as i
import rtm_repair_memodaydory_sandhillthrush as r
from rtm_repair_memodaydory_pineplainfalcon import a, c, d, e, f, g, q

SEEDS = range(162301001, 162301005)


def fit(seed, kind="memory"):
    return c.fit(seed), *f.train(seed, 1, kind)[:2]


class Episode:
    def __init__(self, seed, n, size, pi, partial=False):
        rng = np.random.default_rng(seed)
        self.size = size
        self.n = n
        self.task = c.Session(rng, n, 0)
        self.w = w = d.World(rng, n, size, d.law(5))
        self.schema = i.Schema(rng, w, False)
        k = rng.choice(4, n, p=pi.ravel())
        reset = np.column_stack([k // 2, k % 2]).ravel()
        names = i.perm(rng, 2 * n, size)
        if partial:
            first, second = names[:, :2].T
            names = np.tile(np.arange(size), (2 * n, 1))
            names[np.arange(2 * n), first] = second
            names[np.arange(2 * n), second] = first
        self._renamed = np.where(reset[:, None], names, np.arange(size))

        def apply(v):
            return i.gather(self._renamed, v)

        w.x = w.x._replace(left=apply(w.x.left), right=apply(w.x.right))
        w.answer = apply(w.answer)
        self.x = w.x

    def observe(self):
        self.order = self.schema.walk()
        self.inv = self.order.argsort(1)
        self.typ = self.task.past.run("flip")
        self.log = self.w.record()
        assert self.schema.calls == 2 * self.n * (self.size - 1)
        assert self.w.calls == self.task.past.calls == 16 * self.n

    def evaluate(self, pred, **kw):
        return a.report(self.task.target(self.w), self.task._type, pred, **kw)


def align(inv, log):
    def y(v):
        return i.gather(inv, v)

    return q.Log(
        log.mode, y(log.left), y(log.right), log.side, y(log.request), y(log.reply)
    )


def coordinates(inv, x):
    return x._replace(left=i.gather(inv, x.left), right=i.gather(inv, x.right))


def features(t, model):
    kind, base, m = model
    inv = t.inv
    x = coordinates(inv, t.x)
    p = e.belief(base, e.kernel(base, t.size), x, align(inv, t.log))
    pc = c.posterior(kind.rate, t.typ)
    u = c.u(t.task, kind, pc)
    vals = d.rows(e.kernel(m, t.size), x)
    return vals, p, pc, u


def channels(x, inv, K, vals, p, u):
    n = vals.shape[-1]
    v = p[:, None]
    raw = np.take_along_axis(v * vals[:, 0] + (1 - v) * vals[:, 1], inv, 1)
    G = np.arange(n) == g.general(x)[:, None]
    old = u[:, None] * raw + (1 - u[:, None]) * raw.sum(1, keepdims=True) * G
    z = np.trace(K)
    blind = i.anonymous(K, x, n, u, v)
    new = blind * np.where(x.left == x.right, z, (1 - z) / (n - 1))[:, None]
    return np.stack([old, new], 1)


def direct(rows, pi):
    return (rows[::2].swapaxes(1, 2) @ pi) @ rows[1::2]


def expand(rows, pi):
    return sum(
        rows[::2, x, :, None] * rows[1::2, y, None, :] * pi[x, y]
        for x in (0, 1)
        for y in (0, 1)
    )


def answer(z):
    size = z.shape[-1]
    key = d.vote(d.norm(z.reshape(-1, size * size)))
    return np.column_stack([key // size, key % size]).ravel()


def individual(z):
    return np.column_stack([d.vote(d.norm(z.sum(2))), d.vote(d.norm(z.sum(1)))]).ravel()


def independent(pi):
    return np.outer(pi.sum(1), pi.sum(0))


def trial(seed, k, model, n=2048):
    size = d.SIZE[k % 4]
    pi = r.POS if k < 4 else r.NEG
    priors = r.fit(seed, size, pi, model[2].kernel)
    est = priors["memory"]
    t = Episode(seed, n, size, pi)
    t.observe()
    vals, p, _, u = features(t, model)
    rows = channels(t.x, t.inv, model[2].kernel, vals, p, u)
    z = direct(rows, est)
    ref = expand(rows, est)
    err = float(abs(z - ref).max())
    assert err < 2.0e-12
    pred = {
        key: answer(direct(rows, value))
        for key, value in dict(
            **priors, shared=r.SHARED, flat=r.FLAT, unlink=independent(est), ideal=pi
        ).items()
    }
    pred.update(direct=answer(ref), single=individual(z))
    np.testing.assert_array_equal(pred["direct"], pred["memory"])
    return t.evaluate(
        pred,
        error=err,
        changed=int((pred["memory"] != pred["unlink"]).sum()),
        conflict=int((pred["memory"] != pred["single"]).sum()),
        tied=int((rows[:, 0].sum(1) == 0).sum()),
        params=est.ravel().tolist(),
    )


def batch(seed):
    model = fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
