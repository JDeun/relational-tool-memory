"""Switch off one active relation and track the next three decisions."""

import json

import numpy as np
import rtm_repair_memodaydory_pinewoodskua as u
from rtm_repair_memodaydory_pinewoodskua import a

SEEDS = range(326301001, 326301009)


def train(first, coef, n=8):
    return u.train(first, coef, n)


def routes():
    return u.routes()


def forward(*args, **kw):
    return u.forward(*args, **kw)


def eligible(gains):
    if len(gains) < 4 or len(gains) > 17 or gains[-1] == 0:
        return None
    return "back" if gains[-2] == 0 and any(gains[:-1]) else "ongoing"


class Delayed:
    def __init__(self, p, ar, models, bank):
        self.terms = {}
        self.gains = {k: [] for k in u.KEYS}
        self.paths = {
            (k, label, mode): u.fresh(p, ar, models, k)
            for k in u.KEYS
            for label in ("back", "ongoing")
            for mode in ("free", "locked")
        }
        for k in u.KEYS:
            bank[k].probe = True

    def step(self, t, obs, bank, pred):
        for k in u.KEYS:
            g = bank[k].gain
            self.gains[k].append(g)
            label = eligible(self.gains[k])
            if label is not None:
                self.terms.setdefault(k + "_" + label, t)
        for (k, label, mode), state in self.paths.items():
            key = k + "_" + label
            pos = self.terms.get(key, 21)
            tag = key + "_" + mode
            if t > pos + 3:
                pred[tag] = pred[k]
                continue
            state.force = (
                0.0 if t == pos else bank[k].gain if mode == "locked" else None
            )
            y = pred[tag] = state.see(*obs)
            if t < pos:
                assert np.max(abs(y - pred[k])) < 1e-10
            if t == pos:
                assert np.max(abs(y - bank[k].center)) < 1e-10

    def finish(self, out, rows):
        out["delayed"] = {}
        for key, t in self.terms.items():
            k = key.split("_")[0]
            v = u.points(rows[t - 3 : t + 4], [k, key + "_free", key + "_locked"])
            assert all(a == b == c for a, b, c in v[:3]) and v[3][1] == v[3][2]
            out["delayed"][key] = [t, v]


def run(*args, **kw):
    return u.run(*args, observer=Delayed, **kw)


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=u.State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
