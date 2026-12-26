"""R5323. Fit a nested trust table using only previously verified histories."""

import json

import numpy as np
import rtm_carry_online_budget_observation_order as joint
import torch

from research.runtime.rtm_split_trust import SplitTrust, accumulate

REG = "64fd794e26b72d52c00a00a9221f08466e68ade8"
prior, risk, f, base = joint.prior, joint.risk, joint.f, joint.base
NAMES = (
    "split",
    "direct",
    "other",
    "off",
    "bilinear",
    "sham",
    "parent",
    "sharedDirect",
    "prior",
    "priorDirect",
    "priorOther",
    "first",
    "odds",
    "F",
)
CEILING = "98d4351b090934928d658e9dd1cc9296898f749e5439509205ec6f55266b51ee"


def train(gates, ref):
    module = joint.bound.routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    data = json.loads(module.BASE.read_text())
    src = risk.load(True)
    assert src[-1] == data["training"] == ref["train"]
    assert data["reads"] == [
        f.pred.sha(p) for p in (risk.repair.run.PATH, risk.transfer.QWEN)
    ]
    stats = torch.zeros((3, 2, 576), dtype=torch.float64)
    n = 0
    for obs, ctx, variants, y, w in prior.training_panels(src, module.restore(data)):
        shared, fixed = map(torch.from_numpy, (obs[3], obs[5]))
        for i, r in enumerate((0, 2, 3)):
            pred = gates[r](ctx, torch.from_numpy(variants[r]))
            stats[i] += accumulate(
                shared, fixed, pred, torch.from_numpy(y), torch.from_numpy(w)
            )
        n += 1
    assert n == 40
    return stats


def forecast(obs, raw, models, gates):
    shared, fixed = map(torch.from_numpy, (obs[3], obs[5]))
    ctx = prior.context(shared)
    z = torch.from_numpy(raw)
    prev = [gates[u](ctx, z[:, r]) for u, r in ((0, 0), (2, 2), (3, 4))]
    own = [model(shared, fixed, v) for model, v in zip(models, prev, strict=True)]
    off, linear, left, direct, right = [
        models[0](shared, fixed, gates[0](ctx, z[:, r])) for r in (1, 8, 3, 2, 9)
    ]
    parent = models[0](shared, fixed, prev[0], coarse=True)
    return torch.stack(
        [
            *own,
            off,
            linear,
            left,
            parent,
            direct,
            *prev,
            z[:, 5],
            z[:, 6],
            z[:, 7],
            right,
        ],
        1,
    ).numpy()


@torch.no_grad()
def report():
    ref = joint.prior_data()
    path = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert f.pred.sha(path) == CEILING
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    stats = train(gates, ref)
    models = [SplitTrust(s) for s in stats]
    src = risk.load(False)
    study = joint.Study(models, gates, src, predictor=forecast)
    replay = prior.Study(gates, observer=study)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80
    windows, error = joint.check(study, ref, json.loads(path.read_text()))
    blocks = {k: v.tolist() for k, v in study.blocks.items()}
    summary = prior.summarize(blocks, NAMES)
    losses = {
        name: int(
            sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in windows.values())
        )
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5323,
        "registration": REG,
        "sources": [joint.bound.LOCK, CEILING],
        "train": ref["train"],
        "test": src[-1],
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "moments": stats.tolist(),
        "parent": [m.parent.tolist() for m in models],
        "trust": [m.rates.tolist() for m in models],
        "blocks": blocks,
        "windows": joint.bound.WINDOWS,
        "windowMethods": ["split", "prior"],
        "gains": windows,
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
