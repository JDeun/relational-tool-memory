"""Widen actual successor support at a fixed alphabet size."""

import json

import numpy as np
import rtm_repair_memodaydory_onyxbridgejay as j
from rtm_repair_memodaydory_onyxbridgejay import c, e, f

SEEDS = range(175101001, 175101005)
WIDTH = (1, 2, 4, 8)


def draw(rng, w, n):
    code = np.arange(-w, w + 1)
    p = 1 + w - abs(code)
    return rng.choice(code, n, p=p / p.sum())


class Generator(e.Cycle):
    def __init__(self, seed, k, n):
        super().__init__(seed, k, n, step=1, size=48)
        self.width = WIDTH[k // 2]

    def reveal(self):
        x = super().reveal()
        pos = e.i.gather(x.inv, x.w.answer)
        delta = draw(np.random.default_rng(self.seed + 14000), self.width, len(pos))
        x.w.answer = e.i.gather(x.order, (pos + delta) % x.size)
        return x


def learn(seed):
    rng = np.random.default_rng(seed + 8000)

    def estimate(w):
        a = 1 + np.bincount(draw(rng, w, 32768) + w, minlength=2 * w + 1)
        return (a / a.sum()).tolist()

    return [estimate(w) for w in WIDTH]


def local(x, v, kernel, op):
    w = len(kernel) // 2
    row = np.arange(len(v.u))
    center = x.inv[row, x.x.left]
    names = np.take_along_axis(
        x.order, (center[:, None] + np.arange(-w - 2, w + 3)) % x.size, 1
    )
    states = f.channels(v._replace(u=np.ones_like(v.u)), op)
    out = np.zeros((*states.shape[:2], 5 + 2 * w))
    for l, p in enumerate(kernel):
        out[:, :, l : l + 5] += p * states
    out *= v.u[None, :, None]
    out[:, row, v.public + w] += (1 - v.u) * states.sum(2)
    return names, out


def dense(x, model, u, kernel):
    idx = np.arange(len(u))
    src = e.origin(x, model[1], idx)
    mat = e.b.e.kernel(model[2], x.size)
    w = len(kernel) // 2

    def step(sign):
        piece = e.branch(x, mat, idx, src, np.ones_like(u), sign, 1)
        raw = np.take_along_axis(piece, x.order, 1)
        full = sum(p * np.roll(raw, l - w, 1) for l, p in enumerate(kernel))
        out = u[:, None] * np.take_along_axis(full, x.inv, 1)
        out[idx, e.g.general(x.x)] += (1 - u) * piece.sum(1)
        return out

    return np.stack([step(False), step(True)])


def trial(seed, k, trained, kernel, n=2048):
    coef, model = trained
    w, u, _, act, y, x = j.s.observe(Generator(seed, k, n), model[0])
    idx = np.minimum(act, 2)
    v = f.view(x, model, u)
    labels, parts = local(x, v, kernel, model[2])
    full = dense(x, model, u, kernel)
    a, ref, err = c.validate(full, w, idx, y, coef)
    weights = c.controls(w, idx, y, coef)
    weights["recent"] = c.weights(j.h.channel(w, coef, "recent"), idx, y)
    weights["memory"] = a
    pred = {key: f.vote(labels, c.mix(parts, r)) for key, r in weights.items()}
    raw = c.mix(parts, a)
    lifted = np.zeros_like(ref)
    np.put_along_axis(lifted, labels, raw, 1)
    err = max(err, float(abs(lifted - ref).max()))
    pred["direct"] = f.vote(np.broadcast_to(np.arange(x.size), ref.shape), ref)
    pred["static"] = f.vote(v.labels, c.mix(f.channels(v, model[2]), a))
    return c.report(
        x,
        pred,
        err,
        {
            "route": j.a.counts(act),
            "width": [int(z) for z in (ref.size, raw.size, (raw > 0).sum())],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    param = learn(seed)
    return [param, [trial(seed + 100 * k, k, trained, param[k // 2]) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
