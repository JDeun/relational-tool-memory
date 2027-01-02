"""Route into a trained gated feed-forward block before evaluating the second direction."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarfieldchat as early
from rtm_repair_memodaydory_ashenridgerail import g, t
from rtm_repair_memodaydory_cedarfieldchat import a, d, dp

SEEDS = range(190901001, 190901005)


def features(gap, p):
    return np.column_stack([np.eye(5)[gap + 2], p, 1 - p])


def activate(x, gate, up):
    y = x @ gate
    return (y / (1 + np.exp(-y))) * (x @ up)


def fit(seed, op, width=12, factor=False):
    # Compile each learned observation kernel on the same input grid.
    gap = np.repeat(np.arange(-2, 3), 21)
    p = np.tile(np.linspace(0.0, 1.0, 21), 5)
    v = a.f.View(None, gap, np.zeros_like(gap), p, np.ones_like(p))
    raw = d.e.inputs(v, op)
    mass = raw.sum(2).reshape(2, 5, 21)[:, :, [0, -1]].copy()
    x = features(gap, p)
    rng = np.random.default_rng(seed + 13000)
    nets = []
    for j in range(2):
        gate, up = rng.normal(0, 0.7, size=(2, 7, width))
        if factor:
            gate[:] = 0
            gate[:5, :5] = np.eye(5)
            gate[:5, 5:10] = np.eye(5)
            up[:] = 0
            up[5, :5] = 1
            up[6, 5:10] = 1
        act = activate(x, gate, up)
        down = np.linalg.lstsq(act, raw[j], rcond=1e-11)[0]
        nets.append((gate, up, down))
    return mass, nets


def setup(v, model):
    mass, nets = model
    x = features(v.gap, v.p)
    z = mass[:, v.gap + 2]
    denom = z[:, :, 0] * (1 - v.p) + z[:, :, 1] * v.p
    return x, nets, denom


def forward(cache, v, S, wt, dense=False):
    x, nets, denom = cache
    n = len(x)
    rows = np.arange(n)
    wt = np.asarray(wt)
    mass = denom * wt
    total = mass.sum(0)
    first = mass.argmax(0)

    def branch(j, idx):
        gate, up, down = nets[j]
        h = np.maximum(activate(x[idx], gate, up) @ down, 0.0)
        norm = h.sum(1)
        h[norm == 0] = 1.0
        h *= (denom[j, idx] / h.sum(1))[:, None]
        proj = sum(h[:, k, None] * S[j, v.labels[idx, k]] for k in range(5))
        return proj * v.u[idx, None]

    if dense:
        out = np.stack([branch(j, rows) for j in (0, 1)])
        out[:, rows, g.public(v)] += denom * (1 - v.u)
        return out
    out = np.zeros((n, S.shape[2]))
    out[rows, g.public(v)] = total * (1 - v.u)

    def add(j, mask):
        ix = rows[mask]
        if len(ix):
            out[ix] += wt[j, ix, None] * branch(j, ix)

    for j in range(2):
        add(j, first == j)
    top = np.partition(out, -2, axis=1)[:, -2:]
    spare = mass[1 - first, rows] * v.u * S.max()
    good = top[:, 1] - top[:, 0] > spare + (S.shape[2] + 1) * 1.0e-12 * total
    done = np.repeat(good.reshape(-1, 2).all(1), 2)
    approx = g.vote(out)
    for j in range(2):
        add(j, (first != j) & ~done)
    return g.vote(out), done, first, approx


def trial(seed, k, trained, n=256, factor=False):
    net = fit(seed, trained[1][2], factor=factor)

    def initial(st, safe, fee, fail, est):
        return early.decide(st, safe, fee, fail, early.train(seed, k, trained, est))

    counts = []

    def substitute(pred, v, w, coef, act, y, paths, model):
        S, _ = d.graph(seed + 12000, k, 0.12)
        cache = setup(v, net)
        idx = np.minimum(act, 2)

        def state(rec, c=coef, obs=y, arm="memory"):
            return a.c.weights(a.h.channel(rec, c, arm), idx, obs)

        hist = []
        for rec in (w, t.edit(w), w, t.edit(w)):
            weights = state(rec)
            out, done, first, one = forward(cache, v, S, weights)
            hist.append((out, done, first, one, np.asarray(weights)))
        for u, z in zip(hist[:2], hist[2:]):
            for l, r in zip(u, z):
                np.testing.assert_array_equal(l, r)
        dense = forward(cache, v, S, hist[0][4], True)
        for rec, part in zip((w, t.edit(w)), hist[:2]):
            np.testing.assert_array_equal(
                g.vote(a.c.mix(dense, a.c.expand(rec, idx, y, coef))), part[0]
            )
        pred["original"] = pred["memory"]
        pred["memory"], pred["one"], pred["after"] = hist[0][0], hist[0][3], hist[1][0]
        pred["direct"] = g.vote(a.c.mix(dense, a.c.expand(w, idx, y, coef)))
        ind = state(w, arm="independent")
        pred["output"] = g.vote(
            a.i.shift(a.c.mix(dense, ind), dense, hist[0][4][0] - ind[0])
        )
        np.testing.assert_array_equal(pred["output"], pred["direct"])
        for key, weight in {
            "none": state(w, obs=0 * y),
            "recent": state(w._replace(z=w.z._replace(q=0 * w.z.q))),
            "independent": ind,
            "reverse": state(w, c=coef * np.array([1, -1])[:, None, None]),
        }.items():
            pred[key] = g.vote(a.c.mix(dense, weight))
        counts.extend(
            [
                int(hist[0][1].sum()),
                int(hist[1][1].sum()),
                int((hist[0][2] != hist[1][2]).sum()),
                int((hist[0][1] != hist[1][1]).sum()),
            ]
        )
        if factor:
            np.testing.assert_allclose(dense, paths, atol=1.0e-12, rtol=0)

    res = dp.trial(seed, k, trained, n, initial=initial, protect=substitute)
    res["info"]["bank"] = counts
    return res


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
