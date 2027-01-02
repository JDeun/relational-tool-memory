"""Transient Dory2 query with two independent sorts of persistent upper state."""

import json
import math

import rtm_repair_memodaydory_greyhen as r
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import unit

P = "model.layers.2."
M = P + "mixer."
MODES = ("native", "commit", "matrix", "conv", "restore", "read")
OFFSETS = (1, 3, 4, 8, 16)


def initial(x):
    return x.new_zeros(len(x), 4, 3, 2), x.new_zeros(len(x), 3, 48)


def step(net, x, carry, read=False):
    state, old = carry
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
        nxt = carry
    else:
        state = state * decay[..., None, None]
        for j in range(3):
            key = k[:, j, ..., None]
            err = (v[:, j] - (key * state).sum(-2)) * beta[:, j, :, None]
            state = state + key * err.unsqueeze(-2)
        out = (state * q[..., None]).sum(-2)
        nxt = (state, window[:, 1:].clone())
    gated = (out / math.sqrt(3)).flatten(1) * F.silu(proj("z"))
    norm = net.norm(gated.reshape(-1, 2, 4)).reshape(-1, 8)
    return x + net.linear(M + "out_proj", norm * net.w[M + "norm.weight"]), nxt


def common(net, x, at):
    carry = initial(x)
    for i in range(at):
        _, carry = step(net, x[:, i], carry)
    return carry


def branch(net, x, at, other, mode, prior):
    if mode == "native":
        return step(net, x[:, at], prior)
    if mode == "commit":
        return step(net, other, prior)
    if mode == "read":
        out, _ = step(net, other, prior, True)
        return out, step(net, x[:, at], prior)[1]
    out, changed = step(net, other, prior)
    _, clean = step(net, x[:, at], prior)
    return out, (
        clean[0] if mode in ("matrix", "restore") else changed[0],
        clean[1] if mode in ("conv", "restore") else changed[1],
    )


def variants(net, x, at, other, modes=MODES):
    prior = common(net, x, at)
    out = {}
    for mode in modes:
        y, s = branch(net, x, at, other, mode, prior)
        values = [y]
        for i in range(at + 1, x.shape[1]):
            z, s = step(net, x[:, i], s)
            values.append(z)
        out[mode] = torch.stack(values, 1)
    return out


def experiment(seed):
    g, _, net, w = r.init(seed)
    at = 5
    x = r.rand(g, 128, 22, 8)
    first = net.layer(x, 0)
    alt = first.clone()
    alt[:, at] += r.rand(g, len(x), 8)
    base = net.layer(first, 1)
    changed = net.layer(alt, 1)
    assert torch.equal(base[:, at + 1 :], changed[:, at + 1 :])
    rows = variants(net, base, at, changed[:, at])
    errors = {}
    for k, z in (("native", base), ("commit", changed)):
        ref = net.layer(z, 2)[:, at:]
        errors[k] = float((ref - rows[k]).abs().max())
        assert errors[k] < 1e-10 and torch.equal(ref @ w > 0, rows[k] @ w > 0)
    for mode in ("read", "restore"):
        assert torch.equal(rows[mode][:, 1:], rows["native"][:, 1:])
    for mode in MODES[1:]:
        err = float((rows[mode][:, 0] - rows["commit"][:, 0]).abs().max())
        assert err < 1e-10 and torch.equal(
            rows[mode][:, 0] @ w > 0, rows["commit"][:, 0] @ w > 0
        )
        errors["tool_" + mode] = err
    baseline = rows["native"] @ w
    result = {}
    for mode in MODES[1:]:
        value = rows[mode] @ w
        result[mode] = [
            [
                int(((value[:, i] > 0) != (baseline[:, i] > 0)).sum()),
                int((value[:, i] != baseline[:, i]).sum()),
                float((value[:, i] - baseline[:, i]).abs().max()),
            ]
            for i in OFFSETS
        ]
    return {"seed": seed, "errors": errors, "suffix": result}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            [experiment(s) for s in range(41401001, 41401007)],
            sort_keys=True,
            allow_nan=False,
        )
    )
