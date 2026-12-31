"""Hold the selected actions and transitions fixed during temperature calibration."""

import json

import numpy as np
import rtm_repair_memodaydory_hazelpineauk as a
import torch

SEEDS = range(322701001, 322701009)
POWERS = (0.5, 0.75, 1.0, 1.25, 1.5)


def temper(y, power):
    if power == 1:
        return y
    v = y**power
    return v / v.sum(-1, keepdims=True)


def choose(row):
    return min(POWERS, key=lambda b: (row[POWERS.index(b)], abs(b - 1), b))


class State(a.State):
    def __init__(self, p, ar, core, w, mode, ratio):
        self.power = w[-1] if len(w) == 81 else 1.0
        super().__init__(p, ar, core, w[:80], mode, ratio)

    def read(self, features):
        y, h, logits = super().read(features)
        z = temper(y, self.power)
        assert a.q.rank(y) == a.q.rank(z)
        return z, h, logits


def forward(data, core, w, mode, ratio, trace=None, losses=None):
    power = w[-1].item() if len(w) == 81 else 1.0
    raw = a.forward(data, core, w[:80], mode, ratio, trace, losses)

    def apply(y):
        v = y.pow(power)
        return v / v.sum(dim=-1, keepdim=True)

    if trace is not None:
        trace[:] = [(s, h, apply(torch.from_numpy(y)).numpy()) for s, h, y in trace]
    return apply(raw)


def train(first, coef, n=8):
    data = a.matched(first, coef, n)
    dev = a.matched(first + 10000, coef, n)
    models, curves = a.fit(data)
    a.calibrate(models, curves, data, dev)
    curves["temperature"] = {}
    for key in ("plus", "minus", "zero", "adjust"):
        w = models[key] if key != "adjust" else np.zeros(80)
        y = a.forward(dev, models["adjust"], torch.from_numpy(w), "memory", 1.0).numpy()
        row = [
            float(np.square(temper(y, b) - dev[-1].numpy()).sum(-1).mean())
            for b in POWERS
        ]
        models["temp" + key] = np.append(w, choose(row))
        curves["temperature"][key] = row
    return models, curves


def routes():
    paths = a.routes()
    for tag in ("memory", "disable", "nofeed", "neither", "half", "contrary"):
        _, mode, ratio = paths[tag]
        paths[tag] = ("tempplus", mode, ratio)
    for key in ("minus", "zero", "adjust"):
        paths["temp" + key] = ("temp" + key, "memory", 1.0)
    return paths


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    settings = {"paths_fn": routes, "cls": State, "execute": forward}
    r = a.run(seed, k, kind, interrupt, coef, flips, models, **(settings | kw))
    for tag in ("plus", "minus", "zero", "adjust"):
        assert (
            r["scores"][tag] == r["scores"]["memory" if tag == "plus" else "temp" + tag]
        )
    return r


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
