"""R1598. Matched supervision for a temporal write in a direct or frozen-LM reader."""

import numpy as np
import rtm_carry_fit as fit
import torch

BLOCKS = "0a6188771e279d17e9fd49ecf98d375e8fb1db0f43f54a4687108407dfa10b9f"
MODES = ("weighted", "detection", "tool", "half")


def load(path, device):
    assert fit.base.train.write.hidden.sha256_file(path) == BLOCKS
    table, idx = fit.load(path, device)
    with np.load(path, allow_pickle=False) as doc:
        a = doc["active"]
        assert a.shape == (128, 16) and a.dtype == np.bool_
        active = torch.tensor(a, device=device, dtype=torch.float64)
    return table, idx, active


def condition(x):
    mass = x.sum(-1)
    base = x[..., 1].sum(-1)

    def probability(num, den):
        return torch.where(
            den > 0, num / den.clamp_min(torch.finfo(x.dtype).tiny), base
        )

    u = probability(x[..., 0, 1], mass[..., 0])
    p = mass[..., 1:].sum(-1)
    v = probability(x[..., 1:, 1].sum(-1), p)
    torch.testing.assert_close(u + (v - u) * p, base, atol=1e-12, rtol=0)
    return u, v - u, p


def objective(mode, q, a, u, d, y):
    assert mode in MODES
    if mode == "detection":
        return (q - a).square()
    if mode == "weighted":
        return (d * (q - a)).square()
    tool = (u + d * q - y).square()
    if mode == "tool":
        return tool
    return 0.5 * (tool + (d * (q - a)).square())


def train(rows, fn, device, blocks, mode):
    assert [s["version"] for s in rows] == [803, 806, 820, 825]
    prev, now = fit.base.inputs(rows, device)
    table, idx, active = blocks
    x = torch.tensor(
        [r["x"] for r in rows], device=device, dtype=torch.float64
    ).reshape(8192, 3, 2)
    labels = torch.tensor(
        [r["y"] for r in rows], device=device, dtype=torch.float64
    ).reshape(8192)
    u, d, p = condition(x)
    torch.testing.assert_close(table[..., 1].sum(-1), p[idx], atol=1e-10, rtol=0)
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    history = []
    for docs, indices, a in zip(
        table.split(2), idx.split(2), active.split(2), strict=True
    ):
        optimizer.zero_grad(set_to_none=True)
        steps = indices.flatten()
        m, delta = fit.base.rotate(prev[steps], now[steps])
        scores = fn(m, delta, w).reshape(2, 16, 3)
        q = fit.intervals(scores, docs)
        loss = objective(mode, q, a, u[indices], d[indices], labels[indices]).mean()
        loss.backward()
        assert loss.isfinite() and w.grad.isfinite().all()
        optimizer.step()
        history.append(float(loss.detach()))
    assert len(history) == 64 and w.isfinite().all() and w.norm() > 0
    return w.detach(), history
