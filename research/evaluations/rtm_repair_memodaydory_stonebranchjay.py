"""One successor lookup before the next event, including the partial recovery term."""

import json
from itertools import permutations

import numpy as np
import rtm_repair_memodaydory_mistfordfinch as b
from rtm_repair_memodaydory_mistfordfinch import a, c, g, i, r

SEEDS = range(162701001, 162701005)


def triples(K, n):
    # Scale all joint masses by n, including the anonymous channel.
    tri = np.asarray(list(permutations(range(n), 3)))
    prev, mid, nxt = tri.T
    z = np.arange(n)[:, None]
    locked = ((prev == 0) & (mid == z)) | ((mid == 0) & (nxt == z))
    free = (
        (prev != 0) & (mid != 0) & (mid != z) & (nxt != z) & ~((nxt == 0) & (prev == z))
    )
    weight = (locked + free / (n - 3)) / (n - 2)
    weight[0] = 1 / ((n - 1) * (n - 2))
    enc = np.stack([mid, nxt, prev])
    out = np.zeros((n, n, n, 2, n))
    for l in range(3):
        for h in range(3):
            idx = (enc[l] * n + enc[h]) * n + mid
            for direction, v in enumerate((K[l, h], K[h, l])):
                for key, row in enumerate(weight):
                    out[key, :, :, direction] += v * np.bincount(
                        idx, row, minlength=n**3
                    ).reshape(n, n, n)
    err = max(
        float(abs(out[1:].mean(0) - out[0]).max()),
        float(abs(out.sum((1, 2, 4)) / n - 1).max()),
    )
    assert err < 2e-12
    return out, err


class Link:
    def __init__(self, t, rng, gamma, eps, stale=False):
        n = t.size
        z = t._renamed
        if stale:
            alt = rng.choice(4, t.n, p=r.POS.ravel())
            swap = np.column_stack([alt // 2, alt % 2]).ravel()
            z = np.where(swap[:, None], i.perm(rng, len(z), n), np.arange(n))
        anchor = (z == 0).argmax(1)
        order_pos = i.gather(t.inv, anchor)
        successor = i.gather(t.order, (order_pos + 1) % n)
        correct = i.gather(z, successor)
        redraw = rng.integers(1, n, size=len(z))
        raw = np.where(rng.random(len(z)) < eps, redraw, correct)
        self._value = np.where(rng.random(len(z)) < gamma, t.order[:, 1], raw)
        self.calls = 0

    def ask(self, index):
        self.calls += len(index)
        return self._value[index]


def weights(same, n, gamma, eps):
    old = (gamma + (1 - gamma) * (1 - eps)) * same + (1 - gamma) * eps / (n - 1)
    anon = gamma * same + (1 - gamma) * eps / (n - 1)
    link = (1 - gamma) * (1 - eps) / (n - 1)
    return old, anon, link


def respond(t, model, tw, resp, noise, features, only=False):
    v, p, _, u = features
    x = t.x
    old, new = b.channels(x, t.inv, model[2].kernel, v, p, u).transpose(1, 0, 2)
    val = tw[resp, x.left, x.right]
    raw = val[:, 0] * p[:, None] + val[:, 1] * (1 - p[:, None])
    gen = np.arange(t.size) == g.general(x)[:, None]
    known = u[:, None] * raw + (1 - u[:, None]) * raw.sum(1, keepdims=True) * gen
    w, z, h = weights((resp == t.order[:, 1]).astype(float), t.size, *noise)
    y = np.stack([old * w[:, None], new * z[:, None] + h * (new if only else known)], 1)
    fallback = y.sum((1, 2)) == 0
    y[fallback] = np.stack([old, new], 1)[fallback]
    return y, int(fallback.sum())


def config(k):
    return [(0.0, 0.0), (0.3, 0.2), (1.0, 0.0), (0.0, 0.0)][k // 2]


def trial(seed, k, trained, tables, n=2048):
    size = (6, 8)[k % 2]
    noise = config(k)
    model = trained
    pi = r.fit(seed, size, r.POS, model[2].kernel)["memory"]
    rng = np.random.default_rng(seed)
    t = b.Episode(rng, n, size, r.POS)
    t.observe()
    lookup = Link(t, rng, *noise, k >= 6)
    resp = lookup.ask(np.arange(2 * n))
    assert lookup.calls == 2 * n
    features = b.features(t, model)
    vals, p, pc, u = features
    tab, err = tables[size]
    rows, invalid = respond(t, model, tab, resp, noise, features)
    pred = {
        "memory": b.answer(b.direct(rows, pi)),
        "skip": b.answer(
            b.direct(b.channels(t.x, t.inv, model[2].kernel, vals, p, u), pi)
        ),
    }
    for tag, conf, feat in [
        ("detect", noise, features),
        ("naive", (0.0, 0.0), features),
        ("remove", noise, (vals, np.full_like(p, 0.5), pc, u)),
        ("no_type", noise, (vals, p, pc, c.u(t.task, model[0], 0.5))),
    ]:
        v, _ = respond(t, model, tab, resp, conf, feat, tag == "detect")
        pred[tag] = b.answer(b.direct(v, pi))
    if k in (4, 5):
        np.testing.assert_array_equal(pred["memory"], pred["skip"])
    return t.evaluate(
        pred,
        error=err,
        tied=invalid,
        conflict=int((resp != t.order[:, 1]).sum()),
        changed=int((pred["memory"] != pred["detect"]).sum()),
    )


def batch(seed):
    trained = b.fit(seed)
    tables = {n: triples(trained[2].kernel, n) for n in (6, 8)}
    return [0, [trial(seed + k * 100, k, trained, tables) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
