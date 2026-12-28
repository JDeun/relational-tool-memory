"""Point edits to per-rule evidence. All predictions may still require recomputation."""

import json

import numpy as np
import rtm_repair_memodaydory_fernmerlin as f

SEEDS = range(64201001, 64201009)
Q, E = np.array(f.GRID).T[:, :, None, None]


def channels(h, axes):
    ones = (h @ f.t.ENC[:, axes]).T[None]
    zeros = h.sum(1)[None, None] - ones
    z = E**ones * (1 - E) ** zeros
    o = E**zeros * (1 - E) ** ones
    a = z * (1 - Q) + o * Q
    b = o * (1 - Q) + z * Q
    return a, b, z, o


class Tree:
    def __init__(self, h):
        n = len(h)
        assert n > 0 and not n & (n - 1)
        self.h = h.copy()
        self.rules = f.t.grammar(n)
        self.log = np.zeros((2 * n, 3, len(f.GRID), 2 * n))
        self.full = np.zeros(2 * n)
        self.leaves(np.arange(n), np.arange(3))
        for j in range(n - 1, 0, -1):
            self.merge(j, np.arange(3))

    def leaves(self, which, axes):
        n = len(self.h)
        h = self.h[which]
        a, b, _, _ = channels(h, axes)
        values = np.where(
            self.rules.T[which, None, None, :],
            np.log(b).transpose(2, 1, 0)[:, :, :, None],
            np.log(a).transpose(2, 1, 0)[:, :, :, None],
        )
        self.log[(n + which)[:, None], axes] = values
        self.full[n + which] = f.LG[h].sum(1) - f.DEN[h.sum(1)]

    def merge(self, i, axes):
        self.log[i, axes] = self.log[i * 2, axes] + self.log[i * 2 + 1, axes]
        self.full[i] = self.full[2 * i] + self.full[2 * i + 1]

    def edit(self, u, x, y):
        axes = np.flatnonzero(f.t.ENC[x] != f.t.ENC[y])
        assert len(axes) == 2 and self.h[u, x] > 0
        self.h[u, x] -= 1
        self.h[u, y] += 1
        self.leaves(np.array([u]), axes)
        j = (u + len(self.h)) // 2
        while j:
            self.merge(j, axes)
            j //= 2

    def read(self):
        a, b, _, o = channels(self.h, np.arange(3))
        weight = self.log[1].transpose(1, 0, 2)
        best = weight.max(2, keepdims=True)
        v = np.exp(weight - best)
        odds = best[:, :, 0] + np.log(v.mean(2))
        p = f.norm(v) @ self.rules
        adj = (1 - p) * Q * o / a + p * (1 - Q) * o / b
        prob = (E + (1 - 2 * E) * adj).transpose(0, 2, 1)
        bins = np.where(f.t.ENC[None, None], prob[:, :, None], 1 - prob[:, :, None])
        mass = (
            bins[:, :, :, f.IDX]
            .prod(-1)
            .transpose(0, 3, 1, 2)
            .reshape(-1, len(self.h), 4)
        )
        score = odds[:, f.IDX].sum(2).ravel()
        avg, z = f.mix(score[None], mass[None])
        logs = np.r_[score - np.log(len(score)), self.full[1]]
        _, p = f.mix(
            logs[None], np.concatenate((mass, f.norm(self.h + 0.5)[None]), 0)[None]
        )
        return (
            p[0],
            int(logs.round(12).argmax()),
            int(self.full[1] > avg[0] + 1.0e-12),
            z[0],
        )


def snapshot(t):
    p, j, b, z = t.read()
    return (
        t.log.tobytes(),
        t.full.tobytes(),
        p.tobytes(),
        j,
        b,
        z.tobytes(),
    ), f.decide(p)


def trial(rng, spec, n=16):
    truth = f.world(rng, n, 1, spec)
    h, x, y = f.collect(rng, truth, 32)
    i = int(rng.integers(32))
    u, v = x[0, i], y[0, i]
    bad = h[0].copy()
    bad[u, v] -= 1
    bad[u, v ^ 1] += 1
    t = Tree(bad)
    a, b = snapshot(t)
    diff = np.max(abs(t.read()[0] - f.predict(bad[None])[0]["both"][0]))
    t.edit(u, v ^ 1, v)
    c, d = snapshot(t)
    assert c == snapshot(Tree(h[0]))[0]
    err = max(diff, np.max(abs(t.read()[0] - f.predict(h)[0]["both"][0])))
    assert err < 1.0e-11
    t.edit(u, v, v ^ 1)
    assert snapshot(t)[0] == a
    t.edit(u, v ^ 1, v)
    assert snapshot(t)[0] == c
    changed = b[:, 2] != d[:, 2]
    return [
        float(err),
        int(a[3] != c[3]),
        int(a[4] != c[4]),
        int(changed[u]),
        int(changed.sum() - changed[u]),
    ]


def study(seeds=SEEDS):
    def sample(rng):
        return [[trial(rng, e) for _ in range(8)] for e in f.CASES]

    return [sample(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
