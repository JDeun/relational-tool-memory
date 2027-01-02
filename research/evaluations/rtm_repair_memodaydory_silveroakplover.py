"""Learn a wiring-sensitive write from a common set of two-step alternatives."""

import json

import numpy as np
import rtm_repair_memodaydory_mintvaleswift as focused
import rtm_repair_memodaydory_rainforkskua as joint
import torch
from rtm_repair_memodaydory_mintvaleswift import a
from rtm_repair_memodaydory_rainforkskua import local, shared

SEEDS = range(342301001, 342301009)
PATHS = focused.PATHS.copy()
PATHS["likelihood"] = PATHS["memory"]
PATHS.update(
    memory=("wire_real", "factor_wire_fit_real", 0.0),
    wire_reverse=("wire_reverse", "factor_wire_fit_reverse", 0.0),
    wire_same=("wire_real", "factor_wire_fit_reverse", 0.0),
    wire_default=("wire_real", "factor_wire_fit_plain", 0.0),
    wire_legacy=("wire_legacy", "factor_pick_local_rel", 0.0),
    wire_marker=("wire_marker", "factor_pick_local_mass", 0.0),
)
FIELDS = {"real": [0, 1, 2, 3, 4], "reverse": [0, 1, 5, 6, 8], "plain": [0, 1, 0, 1, 0]}


def choose(key, w, f, mass):
    if not key.startswith("fit_"):
        return focused.choose(key, w, f, mass)
    values = f[..., FIELDS[key[4:]]] * np.square(mass)[..., None, None]
    return local.select(shared.rank(values, "rel", w))


def decide(key, w, f, mass):
    if not key.startswith("fit_"):
        return focused.decide(key, w, f, mass)
    values = f[..., FIELDS[key[4:]]] * mass.square()[..., None, None]
    scores = shared.features(values, "rel") @ w
    order = torch.tensor([3, 0, 1, 2, 4, 5, 6, 7])
    return order[
        ((scores.amax(-1, keepdim=True) - scores[..., order]) <= 1e-7).long().argmax(-1)
    ]


class State(focused.State):
    policy = staticmethod(local.choose)
    select_wire = staticmethod(choose)


def forward(data, core, w, mode, ratio, *args, **kwargs):
    if mode.startswith("factor_pick_local_"):
        return local.forward(data, core, w, mode, ratio, *args, **kwargs)
    return focused.forward(data, core, w, mode, ratio, *args, policy=decide, **kwargs)


def teacher(key, w, f, mass):
    return torch.full(mass.shape, 3, dtype=torch.long)


def collect(data, core):
    # Capture inputs on a fixed recent-mode trajectory without using future answers.
    rows = []

    def save(t, f, total, Q):
        if t < 18:
            rows.append(f * total.square()[..., None, None])

    path = focused.forward(
        data, core, None, "factor_wire_teacher", 0.0, policy=teacher, coach=save
    )
    ref = focused.base.forward(data, core, None, "factor_pick_recent", 0.0)
    assert (path - ref).abs().max() < 1e-10
    return torch.stack(rows, 1)


def train(first, coef, n=8):
    models, curves = focused.train(first, coef, n)
    data = a.model.matched(first, coef, n)
    inputs = collect(data, models["adjust"])
    old, cost, error = joint.examples(data, models["adjust"])
    curves["joint_error"] = error
    curves["wire"] = {}
    for key in ("real", "reverse", "legacy", "marker"):
        x = inputs[..., FIELDS[key]] if key in FIELDS else old
        w, curve, err = joint.fit(x, cost, "mass" if key == "marker" else "rel")
        models["wire_" + key] = w
        curves["wire"][key] = [curve, err]
    return models, curves


def run(*args, **kw):
    kw.setdefault("cls", State)
    kw.setdefault("execute", forward)
    kw.setdefault("paths_fn", lambda: PATHS)
    return focused.run(*args, **kw)


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
