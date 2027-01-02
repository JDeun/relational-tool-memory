"""R3325–3333. Train the two writes on the actual interval until the next read."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_orders as previous
import torch

data = previous.data
fit = previous.fit
PATH = data.root / "rtm-autoresearch-3333-interval.npz"


def batch(d, rows):
    # Align the second read with the first new observation after the reply.
    # Only the fitting panels contribute to features or gradient targets.
    p = d["first"][:5]
    q = d["second"][:5]
    v = d["nextStep"][:5]
    u = d["arrival"][:5]
    later = v > u
    last = rows[:5].copy()
    i, t, h, j = np.where(np.broadcast_to(later[:, None, :, None], p.shape[:-1]))
    assert len(i) == 539 * 2 * 9
    a = p[i, t, h, j, v[i, h]]
    b = q[i, t, h, j, v[i, h]]
    z = last[i, t, h, j].copy()
    assert not z[:, 1, 6].any()
    z[:, 1, 2:5] = np.stack([a, b, b - a], axis=-1)
    z[:, 1, 6] = 1.0
    z[:, 1, 7] = a - z[:, 0, 6]
    last[i, t, h, j] = z
    x = np.stack([rows[:5], last], axis=3).reshape(2560, 2, 9, 2, 8)
    live = np.stack([np.ones_like(later), later], axis=-1)
    keep = np.broadcast_to(live[:, None], (5, 2, 256, 2)).reshape(2560, 2)
    assert keep.sum() == 2560 + 1078
    second = later[..., None] & (np.arange(64) >= v[..., None])
    masks = np.stack([~second, second], axis=2)[:, None, :, :, None, :]
    delta = q - p
    y = d["targets"][:5, None, :, None, :]
    weights = d["weight"][:5, :, 0]

    def sum_period(value):
        return torch.from_numpy(
            ((value[:, :, :, None] * masks).sum(-1) * weights[:, :, :, None]).reshape(
                2560, 2, 9
            )
        )

    linear = sum_period(2 * (y - p) * delta)
    square = sum_period(delta**2)
    original, old_b, old_a = fit.training(d, rows)
    torch.testing.assert_close(linear.sum(1), old_b, rtol=0, atol=1e-14)
    torch.testing.assert_close(square.sum(1), old_a, rtol=0, atol=1e-14)
    mask = torch.tensor(keep)
    assert not linear[~mask].any() and not square[~mask].any()
    features = torch.from_numpy(x)
    assert torch.equal(original, features[:, 0])
    return features, mask, linear, square


def optimize(reader, items, kind):
    x, keep, b, a = items
    w = fit.model.policy.policy.initial(kind).requires_grad_()
    assert w.numel() == (127 if kind == "mlp" else 128)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    calls = 0
    for step, group in enumerate(fit.order()):
        opt.zero_grad(set_to_none=True)
        live = keep[group]
        rows = x[group][live].reshape(-1, 2, 8)
        calls += len(rows)
        alpha = fit.ratio(fit.model.read(reader, rows, w, kind)).reshape(-1, 9)
        # Average per original history, never per number of reads.
        loss = (a[group][live] * alpha.square() - b[group][live] * alpha).sum() / len(
            group
        )
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
        if (step + 1) % 160 == 0:
            print(kind, step + 1, flush=True)
    assert calls == 32742
    return w.detach().numpy(), np.array(losses)


def run(path, out):
    d, rows = fit.inputs()
    items = batch(d, rows)
    tests = previous.stages(d, rows)
    reader = fit.model.net.Reader(path)
    ordinary = reader.base.net.ordinary()
    assert ordinary.shape == (6, 248320)
    with np.load(fit.base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    doc = {
        "seed": np.array(fit.SEED),
        "source": np.array(fit.prev.LOCK),
        "order": fit.order(),
        "inputs": np.array([data.sha(fit.PATH), data.sha(previous.trial.update.PATH)]),
        "active": items[1].numpy(),
    }
    timing = {"fit": {}}
    for k in fit.base.FIT:
        start = perf_counter()
        doc["w_" + k], doc["loss_" + k] = optimize(reader, items, k)
        timing["fit"][k] = perf_counter() - start
    for name, test in zip(previous.STAGES, tests, strict=True):
        timing[name] = {"read": {}}
        stage = {"w_" + k: doc["w_" + k] for k in fit.base.FIT}
        fit.base.predict(reader, stage, test, timing[name])
        for key in ("audit", *fit.base.base.KINDS):
            doc[name + "_" + key] = stage[key]
    assert torch.equal(ordinary, reader.base.net.ordinary())
    doc["ordinary"] = np.array([6, 0])
    fit.model.save(out, doc)
    with out.with_suffix(".json").open("x") as f:
        print(json.dumps(timing, indent=2, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else PATH)
