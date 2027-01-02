"""Use one assigned check to learn the current partition."""

import json

import numpy as np
import rtm_repair_memodaydory_springislewren as m
from rtm_repair_memodaydory_hazelbaypipit import audit, same
from rtm_repair_memodaydory_springislewren import a, b, f, fit, lut, q, x

SEEDS = range(286901001, 286901009)


def partition(s, pre, masks, i):
    z = []
    for y in (0, 1):
        ev = pre[2][:, i, y].sum(2)
        mass = s * m.expand(np.stack([ev, q.swap(ev, masks[i])]))
        z.append(m.marginal(mass).sum((0, 2)))
    z = np.array(z)
    assert np.max(abs(z.sum(0) - m.marginal(s).sum((0, 2)))) < 1e-10
    return z


def value(z):
    mass = z.sum(1)
    assert mass.min() > 0
    return float(mass @ np.square(z / mass[:, None] - z.sum(0)).sum(1))


def first(vals):
    return int(vals[1] > vals[0] + 1e-12)


class Policy:
    def __init__(self, tick, tag):
        self.tick, self.tag = tick, tag
        self.info = None

    def __call__(self, s, pre, masks, p, bits, signs):
        n = len(signs) + 1
        if n == self.tick:
            pair = (bits[:2].index(bits[2]), 2)
            vals = [value(partition(s, pre, masks, i)) for i in pair]
            now = p.sum(0).max(2).sum(1)[list(pair)]
            h = first(vals)
            best = first(now)
            self.info = {
                "tick": n,
                "prior": same(s),
                "gap": abs(vals[0] - vals[1]),
                "high": pair[h],
                "low": pair[1 - h],
                "sign": bits[2],
                "best": pair[best],
                "cost": float(now[best] - now[h]),
            }
            return {"memory": pair[h], "low": pair[1 - h], "instant": pair[best]}[
                self.tag
            ]
        if 1 <= n - self.tick <= 3:
            return (0, 2, 0)[n - self.tick - 1]
        return x.select(p)


def run(seed, k, kind, interrupt, weights, model, bank, models):
    def stream():
        return m.release(seed, k, kind, interrupt, x.truth(seed, k))

    tick = int(a.stream(seed, 116, k).integers(6, 20))
    rules = {key: Policy(tick, key) for key in ("memory", "low", "instant")}
    rules["greedy"] = None
    paths = {
        name: m.live(stream(), k % 2, models[1], name, choose)
        for name, choose in rules.items()
    }
    info = rules["memory"].info
    assert info == rules["low"].info == rules["instant"].info
    n = tick - 1
    matched = paths["memory" if info["high"] == info["best"] else "low"]
    assert all(
        u.row[2] == v.row[2] and u.after == v.after
        for u, v in zip(matched, paths["instant"], strict=True)
    )
    for v in paths["memory"]:
        m.controls(v, m.evidence(v.prior, v.mask, v.row)[1], weights, model, bank)
    damage = m.validate(paths["memory"], models[1], q.v.c.pivot(seed, k))
    result = m.score(seed, k, kind, interrupt, paths, damage)
    t = m.truth_after(seed, k, kind)[n]
    result["partition_loss"] = {
        key: float(np.square(path[n].probs - np.eye(10)[t]).sum())
        for key, path in paths.items()
    }
    result["check"] = audit(paths, info, damage)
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
