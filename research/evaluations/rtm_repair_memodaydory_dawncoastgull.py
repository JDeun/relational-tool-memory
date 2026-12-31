"""Keep a dormant delta outside the active read during zero-gain gaps."""

import json

import numpy as np
import rtm_repair_memodaydory_pinewoodskua as u
from rtm_repair_memodaydory_pinewoodskua import a

SEEDS = range(327301001, 327301009)


def train(first, coef, n=8):
    return u.train(first, coef, n)


def routes():
    return u.routes()


def forward(*args, **kw):
    return u.forward(*args, **kw)


ARMS = ("retain", "fade", "agree", "conflict", "clear")


def strength(label, age, agree):
    return {
        "retain": 1.0,
        "fade": 0.5**age,
        "agree": float(agree),
        "conflict": float(not agree),
        "clear": 0.0,
    }[label]


class Park:
    def __init__(self, p, ar, models, bank):
        self.candidates = {}
        self.memory = {}
        self.desc = {}
        for k in ("memory", "wide"):
            bank[k].probe = True
            self.desc[k] = []
            self.memory[k] = (0.0, 0, np.zeros_like(bank[k].h))
            for tag in ARMS:
                self.candidates[k + "_" + tag] = u.fresh(p, ar, models, k)

    def step(self, t, obs, bank, pred):
        for k in self.desc:
            base = bank[k]
            g = base.gain
            prev, age, stored = self.memory[k]
            agree = g * prev > 0
            back = bool(prev and age and g)
            self.desc[k].append([g, age, int(back), int(agree)])
            for label in ARMS:
                key = k + "_" + label
                s = self.candidates[key]
                s.force = g
                if not g:
                    keep = s.h
                    s.h = np.zeros_like(s.h)
                elif back:
                    s.h = s.h * strength(label, age, agree)
                pred[key] = s.see(*obs)
                if not g:
                    assert np.all(s.h == 0)
                    s.h = keep if label != "clear" else np.zeros_like(keep)
                if label == "retain":
                    pred[k + "_parkzero"] = s.center
            if back and not any(v[2] for v in self.desc[k][:-1]):
                assert base.before == 0
                for label in ARMS:
                    s = self.candidates[k + "_" + label]
                    if label != "clear":
                        assert (
                            abs(
                                s.before
                                - float(abs(stored).max()) * strength(label, age, agree)
                            )
                            < 1e-10
                        )
                    if not strength(label, age, agree):
                        assert (
                            abs(pred[k + "_" + label] - pred[k + "_clear"]).max()
                            < 1e-10
                        )
            pred[k + "_simplezero"] = self.candidates[k + "_clear"].center
            self.memory[k] = (g, 0, base.h.copy()) if g else (prev, age + 1, stored)

    def finish(self, out, rows):
        out["park"] = {}
        for k, desc in self.desc.items():
            keys = [
                k + "_clear",
                *[k + "_" + z for z in ARMS[:-1]],
                k + "_simplezero",
                k + "_parkzero",
            ]
            out["park"][k] = [desc, u.points(rows, keys)]


def run(*args, **kw):
    return u.run(*args, observer=Park, **kw)


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=u.State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
