"""Replay one retained scalar in a paired gap and sign intervention."""

import json

import numpy as np
import rtm_repair_memodaydory_pinewoodskua as u
from rtm_repair_memodaydory_pinewoodskua import a

SEEDS = range(328101001, 328101009)


def train(first, coef, n=8):
    return u.train(first, coef, n)


def routes():
    return u.routes()


def forward(*args, **kw):
    return u.forward(*args, **kw)


import copy

GAPS = (1, 3, 6)
ARMS = ("save", "clear", "flip", "fade", "direct")


def labels():
    return [
        (str(d) + s, d, g) for d in GAPS for s, g in (("plus", 1.0), ("minus", -1.0))
    ]


def restore(v, gap, label):
    return v * {"save": 1.0, "clear": 0.0, "flip": -1.0, "fade": 0.5**gap}[label]


class Factor:
    def __init__(self, p, ar, models, bank):
        self.prefix = {
            (d, k): u.fresh(p, ar, models, k)
            for d in GAPS
            for k in ("memory", "calculator")
        }
        self.live = {}
        self.saved = {}
        self.distance = {k: [] for k, *_ in labels()}

    def step(self, t, obs, bank, pred):
        if t < 10:
            for (d, k), s in self.prefix.items():
                if t == 10 - d and k == "memory":
                    self.saved[d] = s.h.copy()
                s.force = float(t < 10 - d)
                if not s.force:
                    s.h = np.zeros_like(s.h)
                s.see(*obs)
                if not s.force:
                    assert not np.any(s.h)
        for key, d, g in labels():
            keys = [key + "_" + k for k in ARMS]
            for tag, label in zip(keys, ARMS, strict=True):
                if not 10 <= t < 14:
                    pred[tag] = pred["memory"]
                    continue
                if t == 10:
                    origin = self.prefix[
                        d, "calculator" if label == "direct" else "memory"
                    ]
                    s = self.live[tag] = copy.deepcopy(origin)
                    assert np.array_equal(s.p, origin.p)
                    if label != "direct":
                        s.h = restore(self.saved[d], d, label)
                    s.force = g
                pred[tag] = self.live[tag].see(*obs)
            if 10 <= t < 14:
                y = pred[keys[0]]
                self.distance[key].append(
                    [
                        [
                            float(0.5 * abs(y - pred[k]).sum()),
                            int(a.q.rank(y) != a.q.rank(pred[k])),
                        ]
                        for k in keys[1:]
                    ]
                )

    def finish(self, out, rows):
        out["forced"] = {
            k: [
                u.points(rows[10:14], [k + "_" + tag for tag in ARMS]),
                self.distance[k],
            ]
            for k, *_ in labels()
        }
        out["strength"] = [float(abs(self.saved[d]).max()) for d in GAPS]


def run(*args, **kw):
    return u.run(*args, observer=Factor, **kw)


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=u.State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
