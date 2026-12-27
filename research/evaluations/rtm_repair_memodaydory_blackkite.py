"""One prefix and a backwards terminal Dory2 read; no writes to prefix."""

import json
import math

import rtm_repair_memodaydory_greyhen as r
import rtm_repair_memodaydory_yellowshank as y
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import unit

P = "model.layers.0."
M = P + "mixer."


def pack(net, x):
    u = net.norm(x) * net.w[P + "norm.weight"]
    z = torch.cat([net.linear(M + k + "_proj", u) for k in "vkq"], -1)
    return u, z


def factors(net, u, conv):
    v, k, q = F.silu(conv).split((24, 18, 6), dim=-1)
    rate = net.w[M + "A_log"].exp()
    decay = (
        -rate * F.softplus(net.linear(M + "a_proj", u) + net.w[M + "dt_bias"])
    ).exp()
    beta = net.linear(M + "b_proj", u).sigmoid().view(-1, 3, 4)
    return (
        v.view(-1, 3, 4, 2),
        unit(k.view(-1, 3, 2, 3)).repeat_interleave(2, -2),
        unit(q.view(-1, 2, 3)).repeat_interleave(2, -2),
        decay,
        beta,
    )


def prefix(net, x):
    u, z = pack(net, x)
    kernel = net.w[M + "conv1d.weight"][:, 0]
    conv = (F.pad(z, (0, 0, 3, 0)).unfold(1, 4, 1) * kernel).sum(-1)
    state = x.new_zeros(len(x), 4, 3, 2)
    for i in range(3):
        v, k, _, decay, beta = factors(net, u[:, i], conv[:, i])
        state = state * decay[..., None, None]
        for j in range(3):
            a = k[:, j, ..., None]
            diff = v[:, j] - (a * state).sum(-2)
            state = state + a * (diff * beta[:, j, :, None]).unsqueeze(-2)
    carry = (z.transpose(1, 2) * kernel[:, :3]).sum(-1)
    return state, carry


def terminal(net, saved, x):
    state, carry = saved
    u, z = pack(net, x)
    conv = carry + z * net.w[M + "conv1d.weight"][:, 0, 3]
    v, k, q, decay, beta = factors(net, u, conv)
    tail = x.new_zeros(len(x), 4, 2)
    for j in (2, 1, 0):
        a = beta[:, j, :, None] * (k[:, j] * q).sum(-1, keepdim=True)
        q = q - k[:, j] * a
        tail = tail + a * v[:, j]
    result = (tail + decay[..., None] * (q[..., None] * state).sum(-2)) / math.sqrt(3)
    gated = result.flatten(1) * F.silu(net.linear(M + "z_proj", u))
    norm = net.norm(gated.view(-1, 2, 4)).reshape(-1, 8)
    return x + net.linear(M + "out_proj", norm * net.w[M + "norm.weight"])


def experiment(seed):
    g, axis, net, w = r.init(seed)
    r.train(g, axis, net, w)
    x, _, _ = r.streams(g, axis, 256, 0.57)
    saved = prefix(net, x[:, :3])
    check = [s.clone() for s in saved]
    p = y.random(g, len(x))
    states = []
    ref = []
    for q in (torch.zeros_like(p), torch.ones_like(p), p):
        x[:, -1] = r.question(q)
        states.append(terminal(net, saved, x[:, -1]))
        ref.append(net.layer(x, 0)[:, -1])
    assert all(torch.equal(a, b) for a, b in zip(check, saved, strict=True))

    def evaluate(seq):
        h = torch.stack(seq, 1)
        a = net.layer(h, 1) @ w
        b = y.inner(net, w, y.mix(h[:, :2], p))
        c = y.mix(a[:, :2], p)
        return torch.cat((a, b[:, None], c[:, None]), 1)

    a, b = evaluate(states), evaluate(ref)
    error = float((a - b).abs().max())
    flips = int(((a > 0) != (b > 0)).sum())
    assert error < 1e-10 and flips == 0
    return {
        "seed": seed,
        "comparisons": a.numel(),
        "max_error": error,
        "flips": flips,
        "carry": [s[0].numel() for s in saved],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            [experiment(s) for s in range(39101001, 39101004)],
            sort_keys=True,
            allow_nan=False,
        )
    )
