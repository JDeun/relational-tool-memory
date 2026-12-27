"""Reorder grouped filtering on the upper recurrent layer."""

import json
import math

import rtm_repair_memodaydory_reedfinch as d
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_littletern import compute
from rtm_repair_memodaydory_reedfinch import M, P, r, unit

WIDTH = (24, 18, 6)
K = M + "conv1d.weight"


def tie(net):
    expanded = []
    packed = []
    for tag, k in zip("vkq", net.w[K][:, 0].split(WIDTH), strict=True):
        profile = k.mean(0)
        scale = profile[-1]
        assert scale.abs() > 1e-10 and M + tag + "_proj.bias" not in net.w
        expanded.append(profile.expand_as(k))
        packed.append((net.w[M + tag + "_proj.weight"] * scale, profile[:-1] / scale))
    net.w[K] = torch.cat(expanded)[:, None]
    return packed


def forward(net, x, state, u, past, read):
    def proj(k):
        return net.linear(M + k + "_proj", u)

    packed = torch.cat([F.linear(u + s, w) for w, s in past], 1)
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
    return x + net.linear(M + "out_proj", norm * net.w[M + "norm.weight"]), nxt


def compact(net, x, alt, profile):
    state = d.initial(x)[0]
    history = x.new_zeros((len(x), 3, 8))
    states = []
    out = []
    tool = []

    def norm(v):
        return net.norm(v) * net.w[P + "norm.weight"]

    for i in range(x.shape[1]):
        past = [(w, (history * h[None, :, None]).sum(1)) for w, h in profile]
        if i % 4 == 3:
            a = alt[:, i]
            tool.append(forward(net, a, state, norm(a), past, True)[0])
        a = x[:, i]
        u = norm(a)
        y, state = forward(net, a, state, u, past, False)
        out.append(y)
        states.append(state)
        history = torch.cat((history[:, 1:], u[:, None]), 1)
    return torch.stack(out, 1), torch.stack(tool, 1), torch.stack(states, 1)


def experiment(seed):
    g, _, net, w = r.init(seed)
    x = r.rand(g, 64, 16, 8)
    alt = r.rand(g, 64, 16, 8)
    original = compute(net, x, alt, 3)[0]
    profile = tie(net)
    ref = compute(net, x, alt, 3)[0]
    compacted = compact(net, x, alt, profile)

    def compare(t):
        errors = [float((a - b).abs().max()) for a, b in zip(ref, t, strict=True)]
        flips = [
            int(((a @ w > 0) != (b @ w > 0)).sum())
            for a, b in zip(ref[:2], t[:2], strict=True)
        ]
        return {"errors": errors, "flips": flips}

    valid = compare(compacted)
    assert sum(valid["flips"]) == 0 and max(valid["errors"]) < 1e-10
    return {"seed": seed, "changed": compare(original), "reordered": valid}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            [experiment(s) for s in range(42301001, 42301007)],
            sort_keys=True,
            allow_nan=False,
        )
    )
