"""R5331. Fit evidence and order gains independently on historical paths."""

import json

import numpy as np
import rtm_carry_online_budget_split_trust as split
import torch

from research.runtime.rtm_centered_scale import center
from research.runtime.rtm_group_trust import indices
from research.runtime.rtm_two_gain import TwoGain, moments

REG = "12e463ff94d92597a46c934acf8a656c97e30873"
LOCK = "c9665bd686fab94ee6f6a20f089aa6629a62e3171317c57e5a72621b3441ce14"
prior, risk, f, base, joint = split.prior, split.risk, split.f, split.base, split.joint
NAMES = ("both", *split.NAMES[1:6], "refit", *split.NAMES[7:])


def train(gates, ref):
    module = joint.bound.routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    data = json.loads(module.BASE.read_text())
    src = risk.load(True)
    assert src[-1] == data["training"] == ref["train"]
    assert data["reads"] == [
        f.pred.sha(p) for p in (risk.repair.run.PATH, risk.transfer.QWEN)
    ]
    stats = torch.zeros((3, 5, 288), dtype=torch.float64)
    n = 0
    for obs, ctx, variants, y, w in prior.training_panels(src, module.restore(data)):
        k = indices(torch.from_numpy(obs[3]), torch.from_numpy(obs[5]))
        a = torch.from_numpy(variants[1])
        p = gates[1](ctx, a)
        for i, r in enumerate((0, 2, 3)):
            d = center(a, torch.from_numpy(variants[r]))
            stats[i] += moments(
                k,
                p,
                torch.from_numpy(obs[5]),
                d,
                torch.from_numpy(y),
                torch.from_numpy(w),
            )
        n += 1
    assert n == 40
    return stats


def forecast(obs, raw, models, gates, *, replacement=None):
    shared, fixed = map(torch.from_numpy, (obs[3], obs[5]))
    ctx = prior.context(shared)
    k = indices(shared, fixed)
    original = fixed
    if replacement is not None:
        if (
            replacement.shape != fixed.shape
            or not ((replacement >= 0) & (replacement <= 1)).all()
        ):
            raise ValueError("Invalid alternative forecast")
        fixed = replacement
    z = torch.from_numpy(raw)
    a = z[:, 1]
    p = gates[1](ctx, a)
    scores = [center(a, z[:, r]) for r in (0, 2, 4, 1, 8, 3, 9)]
    d = scores[0]
    assert d.mean(0).abs().max() < 1e-12
    assert torch.equal(center(a.roll(1, 0), z[:, 0].roll(1, 0)), d.roll(1, 0))
    own = [models[i](k, p, fixed, scores[i]) for i in range(3)]
    off, linear, left, right, shared_direct = [
        models[0](k, p, fixed, scores[r]) for r in (3, 4, 5, 6, 1)
    ]
    torch.testing.assert_close(
        off, p + models[0].table[0, k] * (fixed - p), rtol=0, atol=1e-14
    )
    if replacement is None:
        unit = models[0](k, p, fixed, d, refit=True)
    else:
        unit = models[0](k, p, original, d)
        inactive = models[0].table[0, k] == 0
        assert torch.equal(own[0][:, inactive], unit[:, inactive])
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
def report(source=f.ROOT / "rtm-autoresearch-5329-centered-scale.json"):
    assert f.pred.sha(source) == LOCK
    old = json.loads(source.read_text())
    ref = joint.prior_data()
    path = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert f.pred.sha(path) == split.CEILING
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    stats = train(gates, ref)
    collapsed = stats[:, [2, 4]].reshape(3, 2, 3, 24, 4).sum(3).reshape(3, 2, 12)
    np.testing.assert_allclose(
        collapsed.numpy(), old["moments"], atol=1e-12, rtol=1e-11
    )
    models = [TwoGain(s) for s in stats]
    src = risk.load(False)
    study = joint.Study(models, gates, src, predictor=forecast)
    replay = prior.Study(gates, observer=study)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80
    windows, error = joint.check(study, ref, json.loads(path.read_text()))
    compared = {}
    for k, row in study.blocks.items():
        before = np.asarray(old["blocks"][k])[..., 0].mean(0)
        np.testing.assert_allclose(
            before, np.asarray(old["gains"][k])[0, ..., 0], rtol=0, atol=1e-12
        )
        delta = row[..., 0].mean(0) - before
        np.testing.assert_allclose(
            delta, np.asarray(windows[k])[0, ..., 0] - before, rtol=0, atol=1e-12
        )
        compared[k] = delta.tolist()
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
        "run": 5331,
        "registration": REG,
        "sources": [LOCK, joint.bound.LOCK, split.CEILING],
        "train": ref["train"],
        "test": src[-1],
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "moments": stats.tolist(),
        "tables": [m.table.tolist() for m in models],
        "refit": [m.common.tolist() for m in models],
        "versus5329": compared,
        "blocks": blocks,
        "windows": joint.bound.WINDOWS,
        "windowMethods": ["both", "prior"],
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
