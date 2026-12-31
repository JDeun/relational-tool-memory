"""One additional check at matched sign under uncertainty about origin."""

import json

import numpy as np
import rtm_repair_memodaydory_springislewren as m
from rtm_repair_memodaydory_springislewren import a, b, f, fit, lut, q, x

SEEDS = range(286501001, 286501009)


def same(state):
    return float(state.sum((1, 3))[m.MATCH].sum())


def partition(s, pre, masks, i):
    z = []
    for y in (0, 1):
        ev = pre[2][:, i, y].sum(2)
        mass = s * m.expand(np.stack([ev, q.swap(ev, masks[i])]))
        v = same(mass)
        z.append([mass.sum() - v, v])
    z = np.array(z)
    assert abs(z.sum() - 1) < 1e-10 and abs(z[:, 1].sum() - same(s)) < 1e-10
    return z


def value(z):
    mass = z.sum(1)
    return float(mass @ np.square(z[:, 1] / mass - z[:, 1].sum()))


class Policy:
    def __init__(self, high):
        self.high = high
        self.info = None

    def __call__(self, s, pre, masks, p, bits, signs):
        n = len(signs) + 1
        if self.info is not None:
            k = n - self.info["tick"]
            if 1 <= k <= 3:
                return (0, 2, 0)[k - 1]
        elif 4 <= n <= 21 and 0.25 <= same(s) <= 0.75:
            pair = (bits[:2].index(bits[2]), 2)
            z = [partition(s, pre, masks, i) for i in pair]
            vals = list(map(value, z))
            if abs(vals[0] - vals[1]) > 1e-5:
                h = int(vals[1] > vals[0])
                self.info = {
                    "tick": n,
                    "prior": same(s),
                    "gap": abs(vals[0] - vals[1]),
                    "high": pair[h],
                    "low": pair[1 - h],
                    "sign": bits[2],
                }
                return pair[h if self.high else 1 - h]
        return x.select(p)


def audit(paths, info, damage):
    left, right = paths["memory"], paths["low"]
    n = info["tick"] - 1 if info else 24
    assert all(
        v.row[2] == u.row[2] and v.after == u.after
        for v, u in zip(left[:n], right[:n], strict=True)
    )
    if not info:
        return None
    assert left[n].row[2] == info["high"] and right[n].row[2] == info["low"]
    assert left[n].row[6] == right[n].row[6] == info["sign"]
    assert all(
        left[n + i].row[2] == right[n + i].row[2] == a0
        for i, a0 in enumerate((0, 2, 0), 1)
    )
    routes = {
        key: (i, key)
        for i, path in enumerate(paths.values())
        for key in path[0].predictions
    }
    windows = []
    for j in range(n, n + 4):
        frames = [(v[j].row, v[j].predictions) for v in paths.values()]
        item = q.v.c.record(frames, routes, damage[j], j)
        windows.append(q.a.summary([item], tuple(routes)))
    info.update(window=windows)
    return info


def run(seed, k, kind, interrupt, weights, model, bank, models):
    def stream():
        return m.release(seed, k, kind, interrupt, x.truth(seed, k))

    high, low = Policy(True), Policy(False)
    rules = {"memory": high, "low": low, "greedy": None}
    paths = {
        name: m.live(stream(), k % 2, models[1], name, choose)
        for name, choose in rules.items()
    }
    assert high.info == low.info
    for v in paths["memory"]:
        m.controls(v, m.evidence(v.prior, v.mask, v.row)[1], weights, model, bank)
    damage = m.validate(paths["memory"], models[1], q.v.c.pivot(seed, k))
    result = m.score(seed, k, kind, interrupt, paths, damage)
    result["check"] = audit(paths, high.info, damage)
    return result


def batch(seed, idx, weights, model, bank, models):
    return [
        run(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    models = fit(seeds[0] + 50000)
    reports = [batch(s, i, weights, model, bank, models) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [coef.tolist() for coef in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
