"""Trade projection calls against persistent convolution history."""

import json
import math

import rtm_repair_memodaydory_reedfinch as d
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_reedfinch import M, P, r, unit


def apply(net, x, state, old, read=False):
    u = net.norm(x) * net.w[P + "norm.weight"]

    def proj(k):
        return net.linear(M + k + "_proj", u)

    z = torch.cat([proj(k) for k in "vkq"], 1)
    window = torch.cat((old, z[:, None, :]), 1)
    packed = (window.transpose(1, 2) * net.w[M + "conv1d.weight"][:, 0]).sum(-1)
    v, k, q = F.silu(packed).split((24, 18, 6), dim=1)
    v = v.reshape(-1, 3, 4, 2)
    k = unit(k.reshape(-1, 3, 2, 3)).repeat_interleave(2, -2)
    q = unit(q.reshape(-1, 2, 3)).repeat_interleave(2, -2)
    beta = proj("b").sigmoid().view(-1, 3, 4)
    decay = (
        -net.w[M + "A_log"].exp() * F.softplus(proj("a") + net.w[M + "dt_bias"])
    ).exp()
    if read:
        tail = torch.zeros_like(v[:, 0])
        for j in (2, 1, 0):
            h = (q * k[:, j]).sum(-1, keepdim=True) * beta[:, j, :, None]
            tail = tail + h * v[:, j]
            q = q - h * k[:, j]
        out = tail + decay[..., None] * (state * q[..., None]).sum(-2)
        nxt = state
    else:
        state = state * decay[..., None, None]
        for j in range(3):
            key = k[:, j, ..., None]
            err = (v[:, j] - (key * state).sum(-2)) * beta[:, j, :, None]
            state = state + key * err.unsqueeze(-2)
        out = (state * q[..., None]).sum(-2)
        nxt = state
    gated = (out / math.sqrt(3)).flatten(1) * F.silu(proj("z"))
    norm = net.norm(gated.reshape(-1, 2, 4)).reshape(-1, 8)
    return x + net.linear(M + "out_proj", norm * net.w[M + "norm.weight"]), nxt, u, z


def compute(net, x, alternate, cap):
    state, _ = d.initial(x)
    slots = [None] * 3
    calls = 0
    out = []
    tool = []
    states = []
    for i in range(x.shape[1]):
        saved = []
        for s in slots:
            if s is None:
                v = x.new_zeros(len(x), 48)
            elif s.shape[-1] == 8:
                v = torch.cat([net.linear(M + k + "_proj", s) for k in "vkq"], 1)
                calls += 1
            else:
                v = s
            saved.append(v)
        old = torch.stack(saved, 1)
        if i % 4 == 3:
            tool.append(apply(net, alternate[:, i], state, old, True)[0])
        y, state, u, z = apply(net, x[:, i], state, old)
        states.append(state)
        out.append(y)
        slots = [
            None
            if slots[j + 1] is None
            else (saved[j + 1] if j < cap else slots[j + 1])
            for j in range(2)
        ] + [z if cap == 3 else u]
    assert sum(v.shape[1] for v in slots) == 24 + 40 * cap
    return (torch.stack(out, 1), torch.stack(tool, 1), torch.stack(states, 1)), calls


def experiment(seed):
    g, _, net, w = r.init(seed)
    x = r.rand(g, 64, 16, 8)
    alt = r.rand(g, 64, 16, 8)
    baseline, _ = compute(net, x, alt, 3)
    assert torch.allclose(net.layer(x, 2), baseline[0], rtol=0, atol=1e-10)
    result = []
    for cap in range(4):
        current, extra = compute(net, x, alt, cap)
        err = max(
            float((a - b).abs().max()) for a, b in zip(current, baseline, strict=True)
        )
        flips = sum(
            int(((a @ w > 0) != (b @ w > 0)).sum())
            for a, b in zip(current[:2], baseline[:2], strict=True)
        )
        assert err < 1e-10 and flips == 0
        result.append(
            {
                "cap": cap,
                "extra": extra,
                "projections": 20 + extra,
                "history": 24 + 40 * cap,
                "state": 24,
                "err": err,
                "flips": flips,
            }
        )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            [experiment(seed) for seed in range(41901001, 41901007)],
            sort_keys=True,
            allow_nan=False,
        )
    )
