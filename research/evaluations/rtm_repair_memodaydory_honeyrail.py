"""Select before observing. All policies share a frozen response decoder."""

import json

import numpy as np
import rtm_repair_memodaydory_cloversnipe as w

h, c, g = w.h, w.c, w.g
SEEDS = range(67701001, 67701009)


def strata(o):
    a, b, s = w.flags(o)
    return 4 * a + 2 * b + s


def design(o):
    v = c.feat(o.events)
    j = np.eye(8)[strata(o)]
    sign = o.events[:, 0, 2:3] * 2 - 1
    return np.column_stack((v, j, j * sign))


def relation(o):
    v = h.features(o)
    diff = g.ATTR[w.align(o)] * g.ATTR[o.targets]
    return np.concatenate((v, diff, diff * v[:, :, :1]), axis=2)


def regress(o, z):
    f = h.family(o)
    v = np.take_along_axis(z.change, f, axis=1)
    x = relation(o)
    y = 2.0 * w.fire(o, z) - 1
    free = []
    for j in (0, 1):
        row = []
        for t in (0, 1):
            b = (f == j) & (v == t)
            row.append(c.ridge(x[b], y[b], 8))
        free.append(row)
    return np.array(free), c.ridge(
        x.reshape(-1, x.shape[2]), (y * (1 - 2 * v)).ravel(), 8
    )


def links(o, params):
    x = relation(o)
    f = h.family(o)
    v = c.BITS[:, f].transpose(1, 0, 2)
    u, a = params
    p = np.einsum("bni,bkni->bkn", x, u[f[:, None], v])
    q = (x @ a)[:, None] * (1 - 2 * v)

    def joint(hat):
        prob = ((hat + 1) / 2).clip(0.01, 0.99)
        return np.where(
            c.BITS[None, None], prob[:, :, None, :], 1 - prob[:, :, None, :]
        ).prod(3)

    return (joint(p) + joint(q)) / 2


def fit(o, z, record):
    a, _, y = record
    key = z.change @ np.array([2, 1])
    x = design(o)
    freq = np.full((8, 2, 2, 4), 0.5)
    np.add.at(freq, (strata(o), a, y, key), 1)
    freq /= freq.sum(2, keepdims=True)
    p = c.ridge(x, np.eye(4)[key])
    j = np.eye(8)[4 * y + key]
    q = np.stack([c.ridge(x[a == i], j[a == i]) for i in (0, 1)])
    return (p, freq, q), regress(o, z)


def train(rng, n=1024, eps=0.1):
    o, z = w.pool(rng, n)
    return fit(o, z, w.log(o, z, rng.random(len(o.x)), eps))


def decode(m, o):
    (p, freq, q), link = m
    x = design(o)
    f = c.norm(x @ p)[:, None, None, :] * freq[strata(o)]
    d = c.norm(np.einsum("bi,aij->baj", x, q).reshape(len(x), 2, 2, 4), axis=(2, 3))
    return {"fact": f, "direct": d, "avg": (f + d) / 2}, links(o, link)


def raw(j, l):
    return np.einsum("bayk,bkt->bayt", j, l)


def quality(j, l):
    return c.quality(raw(j, l))


def choose(v):
    return v.round(12).argmax(1)


def plans(p, l):
    j = p["avg"]
    a = choose(quality(j, l))
    return {
        "pair": a,
        "cause": c.route(j),
        "audit": np.zeros_like(a),
        "execute": np.ones_like(a),
        "rotate": np.roll(a, 1),
        "fact": choose(quality(p["fact"], l)),
        "direct": choose(quality(p["direct"], l)),
    }


def predict(j, l, a, r):
    v = j[np.arange(len(a)), a, r]
    cond = v / v.sum(1, keepdims=True)
    return c.decide(h.blend(l, cond)), c.decide(cond)[:, 2]


def observe(o, z, p, l, actions, readers=None):
    outputs = {}
    for name, a in actions.items():
        arm = "avg" if readers is None else readers.get(name, "avg")
        r = w.probe(o, z, a)
        outputs[name] = predict(p[arm], l, a, r)
    return outputs


def score(o, z, actions, outputs, base="pair"):
    y = w.fire(o, z)
    key = np.column_stack((y, y @ np.array([2, 1])))
    cause = z.change @ np.array([2, 1])
    origin = outputs[base][0]
    old = origin[:, 2] == key[:, 2]
    out = {}
    for name, (guess, cls) in outputs.items():
        a = actions[name]
        same = a == actions[base]
        assert np.array_equal(origin[same], guess[same])
        hit = guess == key
        pair = hit[:, 2]
        assert np.sum(pair != old) <= (~same).sum()
        out[name] = np.r_[
            hit.sum(0),
            (cls == cause).sum(),
            a.sum(),
            (~same).sum(),
            (pair & ~old).sum(),
            (~pair & old).sum(),
            (a != w.preference(o)).sum(),
        ].tolist()
    return out


def evaluate(m, o, z):
    p, l = decode(m, o)
    actions = plans(p, l)
    outputs = observe(o, z, p, l, actions)
    fixed = {k: actions["pair"] for k in p}
    readers = observe(o, z, p, l, fixed, {k: k for k in p})
    truth = w.fire(o, z) @ np.array([2, 1])
    return {
        "policies": score(o, z, actions, outputs),
        "same": {k: int((r[0][:, 2] == truth).sum()) for k, r in readers.items()},
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    o, z = w.pool(rng, 1024)
    u = rng.random(len(o.x))
    models = [fit(o, z, w.log(o, z, u, e)) for e in w.EPS]

    def group(e):
        obs, state = w.panel(rng, e, 128)
        return [evaluate(m, obs, state) for m in models]

    return [group(e) for e in range(4)]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
