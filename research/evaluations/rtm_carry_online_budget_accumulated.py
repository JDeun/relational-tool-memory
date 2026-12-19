"""R3713-3717. Accumulate eight equal gradients without adding any evidence."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_deviation as train
import torch

base = train.base
fit = base.fit


def output(seed):
    return (
        train.ROOT
        / f"rtm-autoresearch-{3713 + train.SEEDS.index(seed)}-accumulated.npz"
    )


def loss(reader, items, kind, w, group):
    x, keep, b, a = items
    live = keep[group]
    rows = x[group][live].reshape(-1, 2, 8)
    alpha = fit.ratio(base.model.read(reader, rows, w, kind)).reshape(-1, 9)
    objective = (a[group][live] * alpha.square() - b[group][live] * alpha).sum() / len(
        group
    )
    return objective, len(rows)


def optimize(reader, items, kind):
    w = base.model.policy.policy.initial(kind).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    history = []
    calls = 0
    for j, groups in enumerate(fit.order().reshape(80, 8, 4)):
        opt.zero_grad(set_to_none=True)
        for g in groups:
            cost, count = loss(reader, items, kind, w, g)
            (cost / 8).backward()
            calls += count
            history.append(cost.item())
        assert torch.isfinite(w.grad).all()
        opt.step()
        if (j + 1) % 20 == 0:
            print(kind, j + 1, calls, flush=True)
    assert calls == 32742 and len(history) == 640 and int(opt.state[w]["step"]) == 80
    return w.detach().numpy(), np.array(history)


def check():
    (x, keep, b, a), _ = base.training()
    z = x.numpy()[keep.numpy()].reshape(-1, 2, 8)[:, 1]
    x = torch.from_numpy(train.transform(x.numpy(), z.mean(0), z.std(0).clip(min=0.05)))
    items = x, keep, b, a
    # Only the independent tiny MLP needs no loaded backbone.
    kind = "mlp"
    w = base.model.policy.policy.initial(kind)
    w[119:126].copy_(w[:7])
    w.requires_grad_()
    worst = 0.0
    for seed in train.SEEDS:
        with patch.object(fit, "SEED", seed):
            groups = fit.order().reshape(80, 8, 4)
        for j in (0, 39, 79):
            parts = [loss(None, items, kind, w, g) for g in groups[j]]
            merged, count = loss(None, items, kind, w, groups[j].ravel())
            assert count == sum(n for _, n in parts)
            grad = torch.autograd.grad(merged, w)[0]
            total = sum(torch.autograd.grad(v / 8, w)[0] for v, _ in parts)
            err = max(
                float((total - grad).abs().max()),
                abs(merged.item() - np.mean([v.item() for v, _ in parts])),
            )
            worst = max(err, worst)
    assert worst < 1e-14
    print("15 combined gradient checks", worst)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        torch.set_num_threads(1)
        check()
    else:
        torch.set_num_threads(4)
        with (
            train.centered(),
            patch.object(base, "output", output),
            patch.object(base.interval, "optimize", optimize),
        ):
            base.run(Path(sys.argv[1]))
