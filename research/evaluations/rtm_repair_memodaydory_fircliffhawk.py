"""Learn when to retain the cause-wiring coupling after each observation."""

import json

import numpy as np
import rtm_repair_memodaydory_glassbayibis as base
from rtm_repair_memodaydory_glassbayibis import a, prior

SEEDS = range(338701001, 338701009)
PATHS = base.PATHS.copy()
PATHS["fixed"] = PATHS["memory"]
PATHS.update(
    memory=("trust_rel", "factor_rel", 0.0),
    direct_gate=("trust_mass", "factor_mass", 0.0),
    matched_gate=("trust_rel", "factor_mass", 0.0),
    pool=("trust_scalar", "factor_scalar", 0.0),
)


def feature(x, y, mode):
    if mode == "rel":
        return ((y[:, 0] - y[:, 1]) ** 2).sum(-1) @ x.sum((0, 2))
    if mode == "mass":
        return np.square(x).sum()
    return 0.0


class State(base.State):
    def trust(self, info, x, y):
        if self.key not in ("rel", "mass", "scalar"):
            return super().trust(info, x, y)
        val = (
            self.w[0]
            if self.key == "scalar"
            else info @ self.w[:4] + feature(x, y, self.key) * self.w[4]
        )
        return 1.0 / (1.0 + np.exp(-val))


def gate(w, mode, info, x, y):
    if mode == "scalar":
        return w[0].expand(len(x)).sigmoid()
    if mode == "rel":
        term = ((y[:, :, 0] - y[:, :, 1]).square().sum(-1) * x.sum((1, 3))).sum(-1)
    elif mode == "mass":
        term = x.square().sum((1, 2, 3))
    else:
        return base.constant(w, mode, info, x, y)
    return (info @ w[:4] + term * w[4]).sigmoid()


def forward(*args, **kwargs):
    return base.forward(*args, **kwargs, gate=gate)


def train(first, coef, n=8):
    models, curves = base.train(first, coef, n)
    data = a.model.matched(first, coef, n)
    curves["trust"] = {}
    for key in ("rel", "mass", "scalar"):
        w, curve, err = prior.fit(data, models["adjust"], "factor_" + key, forward)
        models["trust_" + key] = w
        curves["trust"][key] = [curve, err]
    return models, curves


def run(*args, **kw):
    kw.setdefault("cls", State)
    kw.setdefault("execute", forward)
    kw.setdefault("paths_fn", lambda: PATHS)
    return base.run(*args, **kw)


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
