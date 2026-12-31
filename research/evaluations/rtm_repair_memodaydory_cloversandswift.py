"""Train a persistent recheck write on the same acquired replies as its controls."""

import json

import numpy as np
import rtm_repair_memodaydory_peachridgeibis as saved
import torch
from rtm_repair_memodaydory_birchparkowl import joint, local, shared
from rtm_repair_memodaydory_peachridgeibis import a, previous

SEEDS = range(342901001, 342901009)
PATHS = saved.PATHS.copy()
PATHS["persist"] = PATHS["memory"]
PATHS.update(
    memory=("history_real", "factor_wire_history_fit_real", 0.0),
    history_reverse=("history_reverse", "factor_wire_history_fit_reverse", 0.0),
    history_same=("history_real", "factor_wire_history_fit_reverse", 0.0),
    history_blind=("history_real", "factor_wire_history_fit_flat", 0.0),
    history_once=("history_once", "factor_wire_history_fit_once", 0.0),
    history_legacy=("history_legacy", "factor_pick_local_rel", 0.0),
    history_marker=("history_marker", "factor_pick_local_mass", 0.0),
)

FIELDS = {
    "real": [0, 1, 2, 3, 4],
    "reverse": [0, 1, 5, 6, 8],
    "flat": [0, 1, 0, 1, 0],
    "once": [0, 1, 4, 7, 4],
}


def choose(key, w, f, mass):
    if not key.startswith("fit_"):
        return saved.choose(key, w, f, mass)
    values = f[..., FIELDS[key[4:]]] * np.square(mass)[..., None, None]
    return local.select(shared.rank(values, "rel", w))


def decide(key, w, f, mass):
    if not key.startswith("fit_"):
        return saved.decide(key, w, f, mass)
    values = f[..., FIELDS[key[4:]]] * mass.square()[..., None, None]
    scores = shared.features(values, "rel") @ w
    order = torch.tensor([3, 0, 1, 2, 4, 5, 6, 7])
    return order[
        ((scores.amax(-1, keepdim=True) - scores[..., order]) <= 1e-7).long().argmax(-1)
    ]


class State(saved.State):
    use_history = staticmethod(choose)


def forward(*args, **kwargs):
    return saved.forward(*args, **kwargs, policy=decide)


def training(first, coef, n, models):
    # Only one selected response is supplied to the teacher and all controls.
    data = list(a.model.matched(first, coef, n))
    data[7] = data[3].clone()
    count = 0
    for i in range(n):
        for k in range(8):
            b = 8 * i + k
            seed = first + i
            flips = a.model.damage(seed, k, a.model.variant(first, k, i))
            _, ar, _, p, stream, checks, details = a.observations(
                seed,
                k,
                a.q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                coef,
                flips,
                models,
                a.choose,
                a.surprise,
            )
            assert abs(data[0][b].numpy() - p).max() < 1e-10
            signs = [2 * int(e[2]) - 1 for e in ar] + [
                2 * int(row[6]) - 1 for row, _, _ in stream
            ]
            assert np.array_equal(data[1][b, :, 40].numpy(), signs)
            for t, (row, mask, pack) in enumerate(stream):
                assert np.array_equal(data[4][b, t].numpy(), mask)
                assert abs(data[7][b, t].numpy() - saved.like(row, mask)).max() < 1e-10
                assert abs(data[5][b, t].numpy() - pack[2]).max() < 1e-10
            if details:
                count += 1
                t = details[0]
                row, mask, pack = checks["calculator"][1]
                assert np.array_equal(data[4][b, t].numpy(), mask)
                data[3][b, t] = torch.as_tensor(saved.like(row, mask))
                data[5][b, t] = torch.as_tensor(pack[2])
    assert 0 < count <= 8 * n
    return data, count


def collect(data, core):
    rows = []

    def coach(t, f, total, Q):
        if t < 18:
            rows.append(f * total.square()[..., None, None])

    y = saved.forward(
        data,
        core,
        None,
        "factor_wire_history_teacher",
        0.0,
        policy=previous.teacher,
        coach=coach,
    )
    ref = saved.base.forward(data, core, None, "factor_pick_recent", 0.0)
    assert (y - ref).abs().max() < 1e-10
    return torch.stack(rows, 1)


def train(first, coef, n=8):
    models, curves = saved.train(first, coef, n)
    data, count = training(first, coef, n, models)
    curves["checks_train"] = count
    current = collect(data, models["adjust"])
    old, cost, err = joint.examples(data, models["adjust"])
    curves["check_joint_error"] = err
    curves["history"] = {}
    for key in ("real", "reverse", "once", "legacy", "marker"):
        features = current[..., FIELDS[key]] if key in FIELDS else old
        w, curve, grad = joint.fit(features, cost, "mass" if key == "marker" else "rel")
        models["history_" + key] = w
        curves["history"][key] = [curve, grad]
    return models, curves


def run(*args, **kw):
    kw.setdefault("cls", State)
    kw.setdefault("execute", forward)
    kw.setdefault("paths_fn", lambda: PATHS)
    return saved.run(*args, **kw)


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
