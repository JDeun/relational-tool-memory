"""Pool evidence across tools without dropping persistent exceptions in observed conditions."""

import json
import math

import numpy as np
import rtm_repair_memodaydory_threadjay as t

SEEDS = range(63801001, 63801017)
GRID = tuple((q, e) for q in (0, 1 / 16, 1 / 4, 1 / 2) for e in (0.1, 0.2))
CASES = ((0.0, 0.1), (1 / 16, 0.1), (0.25, 0.2), None)
SIZES = (4, 8, 16, 32)
IDX = np.array(t.PAIRS)
B = t.ENC[:, :2]
LG = np.array([math.lgamma(x + 0.5) - math.lgamma(0.5) for x in range(1025)])
DEN = np.array([math.lgamma(x + 2.0) for x in range(1025)])


def norm(x):
    return x / x.sum(-1, keepdims=True)


def mix(logmass, values):
    c = logmass.max(-1, keepdims=True)
    a = np.exp(logmass - c)
    w = norm(a)
    return (c[:, 0] + np.log(a.mean(-1)), np.einsum("bi,bitk->btk", w, values))


def axes(h, q, e):
    rules = t.grammar(h.shape[1])
    bits = (h @ t.ENC).transpose(0, 2, 1)
    off = h.sum(-1)[:, None] - bits
    z = e**bits * (1 - e) ** off
    o = e**off * (1 - e) ** bits
    m0 = (1 - q) * z + q * o
    m1 = (1 - q) * o + q * z
    weight = np.log(m0) @ (1 - rules.T) + np.log(m1) @ rules.T
    center = weight.max(-1, keepdims=True)
    alpha = np.exp(weight - center)
    base = norm(alpha) @ rules
    adjusted = (1 - base) * q * o / m0 + base * (1 - q) * o / m1

    def prediction(p):
        return e + (1 - 2 * e) * p

    return (
        center[:, :, 0] + np.log(alpha.mean(-1)),
        prediction(adjusted),
        prediction(q + (1 - 2 * q) * base),
    )


def candidates(h, grid=GRID):
    likelihood = []
    full = []
    fresh = []
    for q, e in grid:
        scores, on, off = axes(h, q, e)
        likelihood.append(scores[:, IDX].sum(-1))
        for p, bag in ((on, full), (off, fresh)):
            v = p.transpose(0, 2, 1)
            likelihoods = np.where(t.ENC[None, None], v[:, :, None], 1 - v[:, :, None])
            bag.append(likelihoods[:, :, :, IDX].prod(-1).transpose(0, 3, 1, 2))
    return tuple(np.concatenate(u, 1) for u in (likelihood, full, fresh))


def table(h):
    evidence = (LG[h].sum(2) - DEN[h.sum(2)]).sum(1)
    return evidence, norm(h + 0.5)


def predict(h):
    score, p, w = candidates(h)
    a, local = mix(score, p)
    _, fresh = mix(score, w)
    _, strict = mix(score[:, :6], p[:, :6])
    b, raw = table(h)
    share = 1 / (1 + np.exp(np.clip(a - b, -600, 600)))
    _, both = mix(np.stack([a, b], 1), np.stack([local, raw], 1))
    return {
        "strict": strict,
        "fresh": fresh,
        "local": local,
        "raw": raw,
        "both": both,
    }, share


def world(rng, n, b, spec):
    if spec is None:
        return rng.dirichlet(np.ones(4), size=(b, n))
    q, e = spec
    rules = t.grammar(n)
    bits = rules[rng.integers(2 * n, size=(b, 2))] ^ (rng.random((b, 2, n)) < q)
    prob = e + (1 - 2 * e) * bits.transpose(0, 2, 1)
    code = t.ENC[:, IDX[rng.integers(3, size=b)]].transpose(1, 0, 2)
    return np.where(code[:, None], prob[:, :, None], 1 - prob[:, :, None]).prod(-1)


def draw(rng, p):
    return (rng.random(p.shape[:-1] + (1,)) > p.cumsum(-1)).sum(-1).clip(max=3)


def collect(rng, truth, steps):
    b, n, _ = truth.shape
    x = rng.integers(n, size=(b, steps))
    i = np.arange(b)[:, None]
    y = draw(rng, truth[i, x])
    h = np.zeros_like(truth, dtype=int)
    np.add.at(h, (i, x, y), 1)
    return h, x, y


def decide(p):
    return np.concatenate(
        [(p @ B) > 0.5 + 1.0e-12, p.round(12).argmax(-1, keepdims=True)], -1
    ).astype(int)


def grade(arms, truth, y, h):
    target = np.concatenate([B[y], y[..., None]], -1)
    start = decide(arms["strict"]) == target
    seen = h.sum(2) > 0
    out = {}
    for k, p in arms.items():
        hit = decide(p) == target
        new = hit[..., 2]
        old = start[..., 2]
        loss = -(truth * np.log(p)).sum(-1)
        acc = (np.eye(4)[decide(p)[..., 2]] * truth).sum(-1)
        out[k] = (
            np.r_[
                hit.sum((0, 1)),
                loss.sum(),
                acc.sum(),
                (new & ~old).sum(),
                (~new & old).sum(),
                (new & seen).sum(),
                (new & ~seen).sum(),
            ]
            .round(9)
            .tolist()
        )
    return out


def run(rng, n, spec, b=16, steps=32):
    truth = world(rng, n, b, spec)
    h, _, _ = collect(rng, truth, steps)
    arms, w = predict(h)
    if spec is None:
        arms["oracle"] = norm(h + 1.0)
    else:
        arms["oracle"] = mix(*candidates(h, [spec])[:2])[1]
    y = draw(rng, truth)
    return {
        "seen": int((h.sum(2) > 0).sum()),
        "share": float(w.mean()),
        "scores": grade(arms, truth, y, h),
    }


def study(seeds=SEEDS):
    def trial(rng):
        return [[run(rng, n, spec) for n in SIZES] for spec in CASES]

    return [trial(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
