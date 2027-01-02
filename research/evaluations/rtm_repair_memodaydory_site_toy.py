"""Multi-site write and deletion exercise on a random, fixed 52-layer network."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_site_fit as ridge
import torch
from rtm_repair_memodaydory_head_toy import fixture
from rtm_repair_memodaydory_site_model import Sites

REG = "0e6fc0483ec3646bfb7721157a98ae747f900ace"
SEEDS = tuple(range(986101, 986109))
SITES = (5, 20, 34, 42)
PLANS = ((5,), (20,), (34,), (42,), (5, 20), (20, 34), (34, 42), (5, 42), (5, 20, 34))
MODES = ("write", "reverse", "delete", "restore")
EPS = {"float32": 2e-5, "float64": 1e-12}


def meta():
    return {
        "registration": REG,
        "seeds": list(SEEDS),
        "sites": list(SITES),
        "plans": list(map(list, PLANS)),
        "modes": list(MODES),
        "threads": 1,
        "loops": 1,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "eps": EPS,
    }


def change(h, w, r, count, sign):
    """Use only current states and the frozen weights, never the held-out labels."""
    if count not in (1, 2, 3) or sign not in (-1, 0, 1):
        raise ValueError("Unknown structure")
    x = h.detach().numpy().astype(np.float64)
    score, agreement = ridge.predict(x[None], w, r)
    pair = score.reshape(-1, 2)
    length = np.linalg.norm(x, axis=-1).reshape(-1, 2)
    cap = 0.05 * length.min(axis=1) / count
    strength = sign * cap * agreement[0].clip(-1, 1)
    weak = abs(pair) < abs(pair[:, ::-1])
    scale = np.where(weak, np.sign(pair[:, ::-1]) * strength[:, None], 0.0)
    d = w / (np.linalg.norm(w) or 1.0)
    return torch.as_tensor(scale.reshape(-1, 1) * d, dtype=h.dtype)


def run_plan(model, ids, loc, plan, heads):
    data = []
    for mode, sign in zip(MODES, (1, -1, 0, 1), strict=True):
        updates = {}

        def write(j, h, sign=sign, updates=updates):
            w, r = heads[j]
            updates[j] = change(h, w, r, len(plan), sign)
            return updates[j]

        margin, trace = model.sites(ids, loc, plan, write)
        data.append(
            (
                torch.stack(list(trace.values())).numpy(),
                torch.stack([updates[j] for j in plan]).numpy(),
                margin.numpy(),
            )
        )
    return dict(
        zip(
            ("states", "deltas", "margin"),
            map(np.stack, zip(*data, strict=True)),
            strict=True,
        )
    )


@torch.no_grad()
def panel(dtype, seeds):
    cfg, weights, *_ = fixture(dtype, seeds[0])
    net = Sites(cfg, weights, chunk=2)
    examples = [fixture(dtype, s)[2:4] for s in seeds]
    states, baseline, last = [], [], []
    for ids, loc in examples:
        margin, trace = net.sites(ids, loc, SITES)
        states.append(torch.stack(list(trace.values())).numpy())
        baseline.append(margin.numpy())
        last.append(ids[torch.arange(8), loc[:, 0]].numpy())
    states = np.stack(states)
    token = np.stack(last)
    yes = token % 2 == 1
    result = {"states": states, "baseline": np.stack(baseline), "token": token}
    folds = []
    for i in range(len(examples)):
        keep = np.arange(len(examples)) != i
        folds.append(
            {j: ridge.fit(states[keep, k], yes[keep]) for k, j in enumerate(SITES)}
        )
    for idx, key in enumerate(("answer", "relation")):
        result[key] = np.array([[row[j][idx] for j in SITES] for row in folds])
    for k, plan in enumerate(PLANS):
        rows = [
            run_plan(net, ids, loc, plan, heads)
            for (ids, loc), heads in zip(examples, folds, strict=True)
        ]
        for field in rows[0]:
            result[f"{k}_{field}"] = np.stack([row[field] for row in rows])
    return result


def collect(dest):
    dest.mkdir()
    arrays = {}
    torch.set_num_threads(1)
    with patch.object(core, "YN", (1, 2)):
        for name in EPS:
            x = panel(getattr(torch, name), SEEDS)
            arrays.update({name + "_" + k: v for k, v in x.items()})
    io.save(dest / "toy.json", meta(), arrays)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
