"""R5329. Isolate the gain of the order-specific contribution."""

import json

import numpy as np
import rtm_carry_online_budget_split_trust as split
import torch

from research.runtime.rtm_centered_scale import CenteredScale, bins, center, moments

REG = "8d202ce98c1608925d5c61655cdf053581d75dae"
prior, risk, f, base, joint = split.prior, split.risk, split.f, split.base, split.joint
NAMES = ("scaled", *split.NAMES[1:6], "unit", *split.NAMES[7:])


def train(gates, ref):
    module = joint.bound.routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    data = json.loads(module.BASE.read_text())
    src = risk.load(True)
    assert src[-1] == data["training"] == ref["train"]
    assert data["reads"] == [
        f.pred.sha(p) for p in (risk.repair.run.PATH, risk.transfer.QWEN)
    ]
    stats = torch.zeros((3, 2, 12), dtype=torch.float64)
    n = 0
    for obs, ctx, variants, y, w in prior.training_panels(src, module.restore(data)):
        k = bins(torch.from_numpy(obs[3]), torch.from_numpy(obs[5]))
        a = torch.from_numpy(variants[1])
        p = gates[1](ctx, a)
        for i, r in enumerate((0, 2, 3)):
            d = center(a, torch.from_numpy(variants[r]))
            stats[i] += moments(k, p, d, torch.from_numpy(y), torch.from_numpy(w))
        n += 1
    assert n == 40
    return stats


def forecast(obs, raw, models, gates):
    shared, fixed = map(torch.from_numpy, (obs[3], obs[5]))
    ctx = prior.context(shared)
    k = bins(shared, fixed)
    z = torch.from_numpy(raw)
    a = z[:, 1]
    p = gates[1](ctx, a)
    scores = [center(a, z[:, r]) for r in (0, 2, 4, 1, 8, 3, 9)]
    d = scores[0]
    assert d.mean(0).abs().max() < 1e-12
    assert torch.equal(center(a.roll(1, 0), z[:, 0].roll(1, 0)), d.roll(1, 0))
    own = [models[i](k, p, scores[i]) for i in range(3)]
    off, linear, left, right, shared_direct = [
        models[0](k, p, scores[r]) for r in (3, 4, 5, 6, 1)
    ]
    assert torch.equal(off, p)
    unit = (p + d).clamp(0, 1)
    prev = [gates[u](ctx, z[:, r]) for u, r in ((0, 0), (2, 2), (3, 4))]
    return torch.stack(
        [
            *own,
            off,
            linear,
            left,
            unit,
            shared_direct,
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
    assert f.pred.sha(path) == split.CEILING
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    stats = train(gates, ref)
    models = [CenteredScale(s) for s in stats]
    src = risk.load(False)
    study = joint.Study(models, gates, src, predictor=forecast)
    replay = prior.Study(gates, observer=study)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80
    windows, error = joint.check(study, ref, json.loads(path.read_text()))
    for k, row in study.blocks.items():
        error = max(
            error, float(abs(row[..., 3] - np.asarray(ref["blocks"][k])[..., 1]).max())
        )
    assert error < 1e-12, error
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
        "run": 5329,
        "registration": REG,
        "sources": [joint.bound.LOCK, split.CEILING],
        "train": ref["train"],
        "test": src[-1],
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "moments": stats.tolist(),
        "scales": [m.rates.tolist() for m in models],
        "blocks": blocks,
        "windows": joint.bound.WINDOWS,
        "windowMethods": ["scaled", "prior"],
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
