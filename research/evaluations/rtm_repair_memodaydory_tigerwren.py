"""Online trust under persistent replacement and transient failures with sparse audits."""

import json
from itertools import product

import numpy as np

SEEDS = range(57001001, 57001017)
LAWS = (
    (0.0, 1 / 8, 0.5),
    (1 / 16, 0.0, 0.5),
    (1 / 32, 1 / 16, 0.5),
    (1 / 12, 1 / 6, 0.25),
)
G, F = np.array(list(product(range(2), repeat=2))).T
Y = 0.1 + 0.8 * (G ^ F)
A = 0.1 + 0.8 * G
REPORT = np.column_stack(((1 - Y) * (1 - G), (1 - Y) * G, Y * (1 - G), Y * G))
INDEX = {
    "replace": [1],
    "repair": [0],
    "fixed": [2],
    "learned": [0, 1, 2, 3],
    "blank": [2],
    "random": [0, 1, 2, 3],
}


def transition(spec):
    a, b, c = spec
    g = np.where(G, 1.0, a)[:, None]
    f = np.where(F, 1 - c, b)[:, None]
    return np.where(G, g, 1 - g) * np.where(F, f, 1 - f)


T = np.stack([transition(s) for s in LAWS])
OUT = T @ REPORT
NEXT = OUT[:, :, 2:].sum(-1)


def generate(rng, spec, batches=16, n=33):
    a, b, c = spec
    shape = (batches, 12)
    g = np.zeros(shape, bool)
    f = np.zeros(shape, bool)
    rows = []
    for _ in range(n):
        g = g | (rng.random(shape) < a)
        f = rng.random(shape) < np.where(f, 1 - c, b)
        y = (g ^ f) ^ (rng.random(shape) < 0.1)
        audit = g ^ (rng.random(shape) < 0.1)
        rows.append((y, audit, g, f))
    return np.array(rows)


def normalize(z):
    return z / z.sum((-1, -2), keepdims=True)


def condition(s, y, prob):
    return normalize(s * np.where(y[..., None, None], prob, 1 - prob))


def start(shape, arm):
    ids = INDEX[arm]
    z = np.zeros((*shape, len(ids), 4))
    z[..., 0] = 1 / len(ids)
    return z


def observe(last, arm, y):
    if arm == "blank":
        prior = np.full_like(last, 0.25)
    else:
        prior = np.einsum("...mi,mij->...mj", last, T[INDEX[arm]])
    return condition(prior, y, Y)


def values(s, arm):
    v = NEXT[INDEX[arm]]
    p = (s * A).sum((-1, -2))
    y = (s * v).sum((-1, -2))
    cov = (s * A * v).sum((-1, -2)) - p * y
    return cov**2 / (p * (1 - p))


def plan(s, arm):
    gain = values(s, arm)
    ids = np.argsort(-gain.round(13), axis=1, kind="stable")[:, :3]
    if arm == "random":
        ids = np.broadcast_to(np.arange(3), ids.shape)
    chosen = np.zeros(gain.shape, bool)
    np.put_along_axis(chosen, ids, True, axis=1)
    return chosen


def update(s, a, mask):
    return np.where(mask[..., None, None], condition(s, np.where(mask, a, False), A), s)


def pred(s, arm):
    return np.einsum("...mi,mij->...j", s, OUT[INDEX[arm]])


def decisions(p):
    return p[..., 2:].sum(-1), p.round(12).argmax(-1)


def run(rows, arm, shared=None):
    last = start(rows[0, 0].shape, arm)
    trace = []
    masks = []
    for i in range(len(rows) - 1):
        y, a, _, _ = rows[i]
        prior = observe(last, arm, y)
        pick = plan(prior, arm)
        chosen = pick if shared is None else shared[i]
        masks.append(chosen)
        last = update(prior, a, chosen)
        trace.append((pred(prior, arm), pred(last, arm), pick))
    return np.array(masks), [np.stack(b) for b in zip(*trace, strict=True)]


def grade(rows, trace, shared):
    before, after, pick = trace
    v, old = decisions(before)
    p, new = decisions(after)
    y, _, g, f = rows[1:].transpose(1, 0, 2, 3)
    label = 2 * y.astype(int) + g
    hit = (p > 0.5 + 1e-13) == y
    good = new == label
    was = old == label
    loss = (y - p) ** 2
    out = [
        hit.mean(),
        good.mean(),
        loss.mean(),
        (good & ~was).mean(),
        (~good & was).mean(),
        np.sum(shared & pick) / shared.sum(),
        ((y - v) ** 2).mean(),
    ]
    for condition in (g & ~rows[:-1, 2], ~f & rows[:-1, 3]):
        out.extend([condition.sum(), loss[condition].sum()])
    return np.array(out).round(10).tolist()


def trial(rows):
    common, _ = run(rows, "fixed")
    return {
        a: [grade(rows, run(rows, a, shared)[1], common) for shared in (None, common)]
        for a in INDEX
    }


def study(seeds=SEEDS):
    def one(rng):
        return [trial(generate(rng, s)) for s in LAWS]

    return [one(np.random.default_rng(s)) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
