"""Estimate the consequence of each block's write with the others held fixed."""

import json

import numpy as np
import rtm_repair_memodaydory_pearlcrestswift as shared
import torch
from rtm_repair_memodaydory_pearlcrestswift import a, base

SEEDS = range(340701001, 340701009)
PATHS = shared.PATHS.copy()
PATHS["shared"] = PATHS["memory"]
PATHS.update(
    memory=("point_rel", "factor_pick_local_rel", 0.0),
    point_mass=("point_mass", "factor_pick_local_mass", 0.0),
    point_same=("point_rel", "factor_pick_local_mass", 0.0),
    applied=("rank_rel", "factor_pick_local_rel", 0.0),
    pooled=("point_rel", "factor_pick_all_rel", 0.0),
)


def select(z):
    # Resolve near-duplicate learned scores before applying the common priority.
    eligible = z >= z.max(-1, keepdims=True) - 1e-7
    return base.ORDER[eligible[..., base.ORDER].argmax(-1)]


def choose(key, w, f, mass):
    if not key.startswith("local_"):
        return shared.choose(key, w, f, mass)
    x = f * np.square(mass)[..., None, None]
    return select(shared.rank(x, key[6:], w))


def decide(key, w, f, mass):
    if not key.startswith("local_"):
        return shared.decide(key, w, f, mass)
    x = f * mass.square()[..., None, None]
    scores = shared.features(x, key[6:]) @ w
    order = torch.tensor([3, 0, 1, 2, 4, 5, 6, 7])
    gap = scores.amax(-1, keepdim=True) - scores[..., order]
    return order[(gap <= 1e-7).long().argmax(-1)]


class State(base.State):
    policy = staticmethod(choose)


def forward(*args, **kwargs):
    return base.forward(*args, **kwargs, policy=decide)


def alternatives(total, Q):
    common = shared.branches(total, Q)
    # Layout of the joint is batch, partition, cause, auxiliary, wiring, mode.
    # Four groups of eight. Only one auxiliary-mode block varies in each group.
    selector = torch.eye(4, dtype=torch.bool).reshape(1, 4, 1, 1, 2, 1, 2)
    changed = torch.where(selector, common[:, None], common[:, None, 3:4])
    assert torch.equal(changed[:, :, 3], common[:, None, 3].expand_as(changed[:, :, 3]))
    return changed.flatten(1, 2)


def examples(data, core):
    rows = []

    def coach(t, f, total, Q):
        if t >= 18:
            return
        x = f * total.square()[..., None, None]
        y, z = shared.predictions(data, core, t, alternatives(total, Q))
        rows.append((x, y[:, 3], z.reshape(len(x), 2, 2, 8, 4)))

    path = base.forward(data, core, None, "factor_pick_recent", 0.0, coach=coach)
    X, near, far = (torch.stack(r, 1) for r in zip(*rows, strict=True))
    assert (near - path[:, 1:19]).abs().max() < 1e-10
    assert (far[..., 3, :] - path[:, 2:, None, None]).abs().max() < 1e-10
    return X, (far - data[-1][:, 2:, None, None, None]).square().sum(-1)


def train(first, coef, n=8):
    models, curves = shared.train(first, coef, n)
    X, cost = examples(a.model.matched(first, coef, n), models["adjust"])
    curves["point"] = {}
    for key in ("rel", "mass"):
        w, curve, error = shared.fit(X, cost, key)
        models["point_" + key] = w
        curves["point"][key] = [curve, error]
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
