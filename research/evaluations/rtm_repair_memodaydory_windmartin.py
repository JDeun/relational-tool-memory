"""Independent training replicates for intervention selection with matched action counts."""

import json
from fractions import Fraction as Q
from math import comb

import numpy as np
import rtm_repair_memodaydory_hollyswift as h

c, g = h.c, h.g
SEEDS = range(66901001, 66901013)
ARMS = ("audit", "execute", "rotate")


def acted(o, z, j, a):
    y = g.probe(o, z, a)
    v = j[np.arange(len(a)), a, y]
    return v / v.sum(1, keepdims=True)


def test(rng, m, l, e, b=256):
    o, z = g.panel(rng, e, b)
    j = c.infer(m, o.events[:, :2])["avg"]
    selected = c.route(j)
    actions = {
        "choose": selected,
        "audit": np.zeros(b, int),
        "execute": np.ones(b, int),
        "rotate": np.roll(selected, 1),
    }
    v = h.links(o, l)["blend"]
    predicted = {k: acted(o, z, j, a) for k, a in actions.items()}
    predicted["none"] = j.sum(2).mean(1)
    raw = {k: c.decide(h.blend(v, p)) for k, p in predicted.items()}
    truth = g.target(o, z)
    correct = np.column_stack((truth, truth @ np.array([2, 1])))
    key = c.resolved(o, z)
    model = raw["choose"][:, 2] == correct[:, 2]
    out = {}
    for k, p in raw.items():
        hit = p == correct
        pair = hit[:, 2]
        gain = np.sum(model & ~pair)
        lost = np.sum(pair & ~model)
        cause = (c.decide(predicted[k])[:, 2] == key).sum()
        out[k] = np.r_[
            hit.sum(0), gain, lost, cause, actions[k].sum() if k in actions else 0
        ].tolist()
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    m = c.fit(rng)
    l = h.fit_link(rng)
    return [test(rng, m, l, i) for i in range(4)]


def signs(delta):
    win = sum(v > 0 for v in delta)
    lose = sum(v < 0 for v in delta)
    n = win + lose
    p = Q(sum(comb(n, j) for j in range(win, n + 1)), 2**n)
    return [win, len(delta) - n, lose, str(p), p <= Q(1, 120)]


def study(seeds=SEEDS):
    rows = [trial(s) for s in seeds]
    stats = {}
    for k in ARMS:
        d = [[e["choose"][2] - e[k][2] for e in s] for s in rows]
        gain = np.sum(d, 0).tolist()
        stats[k] = {
            "signs": signs(list(map(sum, d))),
            "by_env": gain,
            "exclude": [sum(gain) - i for i in gain],
        }
    return {"rows": rows, "stats": stats}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
