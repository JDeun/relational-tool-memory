"""R922. Shared inputs, training schedule and loss for direct and frozen-LM routing."""

import rtm_pair_write_train as train
import torch


def tensors(rows, device):
    x = torch.tensor(rows, device=device, dtype=torch.float32).reshape(-1, 16)
    memory = train.cross.joint_hypothesis_vectors(x, torch.zeros(len(x), device=device))
    return memory, memory[:, 24:32] - memory[:, 16:24]


def fit(data, fn, device):
    mem, delta = tensors(data["train"]["x"], device)
    base, y = [
        torch.tensor(data["train"][k], device=device, dtype=torch.float32).reshape(-1)
        for k in ("margin", "value")
    ]
    assert len(mem) == len(y) == len(base) == 3456
    schedule = torch.tensor(data["order"], device=device, dtype=torch.long)
    assert schedule.shape == (216, 32)
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    losses = []
    for idx in schedule:
        optimizer.zero_grad(set_to_none=True)
        p = base[idx] + fn(mem[idx], delta[idx], w)
        loss = (p - y[idx]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        losses.append(float(loss.detach()))
    return w.detach(), losses
