"""Separate the reliability of fresh coupling from retaining its effect across modes."""

import json

import numpy as np
import rtm_repair_memodaydory_goldencovekite as delayed
from rtm_repair_memodaydory_glassbayibis import prior
from rtm_repair_memodaydory_goldencovekite import a, small

SEEDS = range(339101001, 339101009)
PATHS = delayed.PATHS.copy()
PATHS["delayed"] = PATHS["memory"]
PATHS.update(
    memory=("pair_rel", "factor_joint_rel", 0.0),
    paired_mass=("pair_mass", "factor_joint_mass", 0.0),
    paired_pool=("pair_scalar", "factor_joint_scalar", 0.0),
    paired_same=("pair_rel", "factor_joint_mass", 0.0),
    only_carry=("pair_rel", "factor_joint_carry", 0.0),
    only_write=("pair_rel", "factor_joint_write", 0.0),
    paired_cut=("pair_rel", "factor_joint_cut", 0.0),
)


def parts(mode):
    if mode in ("carry", "write", "cut"):
        return "rel"
    return mode


class State(delayed.State):
    def rates(self, info, x, y):
        if not self.key.startswith("joint_"):
            return super().rates(info, x, y)
        side = self.key.removeprefix("joint_")
        feature = parts(side)
        val = (
            self.w[0]
            if feature == "scalar"
            else info @ self.w[:4] + small.feature(x, y, feature) * self.w[4]
        )
        g = 1.0 / (1.0 + np.exp(-val))
        if side == "cut":
            return 0.0, 0.0
        if side == "write":
            return g, 1.0
        if side == "carry":
            return 1.0, g
        return g, g


def rates(w, mode, info, x, y):
    if not mode.startswith("joint_"):
        return delayed.fixed_rates(w, mode, info, x, y)
    side = mode.removeprefix("joint_")
    g = small.gate(w, parts(side), info, x, y)
    if side == "cut":
        return 0.0, 0.0
    if side == "write":
        return g, 1.0
    if side == "carry":
        return 1.0, g
    return g, g


def forward(*args, **kwargs):
    return delayed.forward(*args, **kwargs, rates=rates)


def train(first, coef, n=8):
    models, curves = delayed.train(first, coef, n)
    data = a.model.matched(first, coef, n)
    curves["joint_trust"] = {}
    for key in ("rel", "mass", "scalar"):
        w, curve, err = prior.fit(
            data, models["adjust"], "factor_joint_" + key, forward
        )
        models["pair_" + key] = w
        curves["joint_trust"][key] = [curve, err]
    return models, curves


def run(*args, **kw):
    kw.setdefault("cls", State)
    kw.setdefault("execute", forward)
    kw.setdefault("paths_fn", lambda: PATHS)
    return delayed.run(*args, **kw)


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
