"""R1011. Change only the state representation. Keep the R1006 mixing endpoints."""

import rtm_record_pair_fit as basic
import torch


def inputs(rows, device, mode):
    assert mode in ("recovered", "merged", "equal", "reverse", "linear")
    x = torch.tensor(rows, dtype=torch.float64).reshape(-1, 2, 4, 2)
    uv = x[:, :, :, 1].sum(-1) * 2
    q = 2 * x[:, 1, 1].sum(-1, keepdim=True)
    z = torch.cat([uv, q], 1).to(device=device, dtype=torch.float32).clamp(0, 1)
    if mode in ("merged", "equal"):
        total = x[:, :, 0] + x[:, :, 3]
        x[:, :, 0] = total if mode == "merged" else total / 2
        x[:, :, 3] = 0 if mode == "merged" else total / 2
    if mode == "reverse":
        x = x.flip(1)
    flat = x.reshape(-1, 16).to(device=device, dtype=torch.float32)
    memory = basic.base.train.cross.joint_hypothesis_vectors(
        flat, torch.zeros(len(flat), device=device)
    )
    return memory, memory[:, 24:32] - memory[:, 16:24], z


def fit(doc, fn, device, mode="recovered"):
    m, d, z = inputs(doc["train"]["x"], device, mode)
    y = torch.tensor(doc["train"]["y"], device=device, dtype=torch.float32).reshape(-1)
    order = torch.tensor(doc["order"], device=device, dtype=torch.long)
    assert len(m) == len(y) == 8192 and order.shape == (512, 32)
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    losses = []
    for ids in order:
        optimizer.zero_grad(set_to_none=True)
        s = fn(m[ids], d[ids], w)
        loss = (basic.combine(z[ids], s) - y[ids]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        losses.append(float(loss.detach()))
    return w.detach(), losses
