"""Learn from a logged probe before the corresponding anchor changes are confirmed."""

import json

import numpy as np
import rtm_repair_memodaydory_shallowswift as s

c, g, h = s.c, s.g, s.h
SEEDS = range(67301001, 67301013)


def counter():
    p = np.array([[45, 15, 5, 35], [15, 45, 35, 5]])
    observed = p @ c.BITS
    assert (observed[0] == observed[1]).all() and p[0].argmax() != p[1].argmax()
    return [p.tolist(), observed.tolist()]


def initial(j, a, y):
    v = j[:, np.arange(len(y)), a, y]
    return s.weight(np.log(v.sum(2)).sum(1)), v


def adapt(rng, m, d):
    o, z, j = s.data(rng, m, d, 64)
    a = rng.integers(2, size=64)
    y = g.probe(o, z, a)
    prior, v = initial(j, a, y)
    truth = c.resolved(o, z)
    pair = np.log(v[:, np.arange(64), truth]).sum(1)
    resolved = pair - np.log(v.sum(2)).sum(1)
    return np.vstack(
        [np.eye(3), np.ones(3) / 3, prior, s.weight(resolved), s.weight(pair)]
    )


def group(rng, m, l, d):
    weights = adapt(rng, m, d)
    o, z, x = s.data(rng, m, d, 256)
    link = h.links(o, l)["blend"]
    answers = []
    for w in weights:
        j = np.einsum("k,kbaij->baij", w, x)
        _, _, p = c.act(o, z, j)
        answers.append([c.decide(h.blend(link, p))[:, 2], c.decide(p)[:, 2]])
    raw = g.target(o, z) @ np.array([2, 1])
    key = c.resolved(o, z)
    return [[int((a == raw).sum()), int((b == key).sum())] for a, b in answers]


def trial(seed):
    rng = np.random.default_rng(seed)
    m = c.fit(rng)
    l = h.fit_link(rng)
    return [group(rng, m, l, d) for d in range(3)]


def study(seeds=SEEDS):
    return {"example": counter(), "rows": [trial(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
