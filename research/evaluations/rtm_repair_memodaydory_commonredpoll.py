"""Replace the last one or two delta-rule heads on a buffered report block."""

import json
import math
from itertools import product

import rtm_repair_memodaydory_greyhen as r
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import recurrent, unit

D = r.D


def paths(tags, c, acc, count=3):
    # c,acc are batch probabilities. Last-write mass includes missing sources separately.
    n, t = tags.shape
    z = torch.tensor(list(product(range(count), repeat=t)))
    w = torch.ones(n, len(z), dtype=D) / count
    c = c[:, None]
    acc = acc[:, None]
    for i in range(t):
        w = w * torch.where(tags[:, i, None] == z[:, i], acc, (1 - acc) / (count - 1))
        if i:
            w = w * torch.where(z[:, i] == z[:, i - 1], c, (1 - c) / (count - 1))
    w = w / w.sum(1, keepdim=True)
    matches = z[:, :, None] == torch.arange(3)
    final = matches & (matches.flip(1).cumsum(1).flip(1) == 1)
    last = (w @ final.to(D).flatten(1)).view(n, t, 3)
    marginal = (w @ matches.to(D).flatten(1)).view(n, t, 3)
    return last, marginal


def hazards(last):
    remaining = 1 - last.flip(1).cumsum(1).flip(1) + last
    return torch.where(remaining > 1e-14, last / remaining, 0.0).clamp(0, 1)


def update(values, last, method):
    n, t, h, f = values.shape
    if method == "direct":
        return (
            (last.transpose(1, 2) @ values.flatten(2)).view(n, 3, h, f).transpose(1, 2)
        )
    state = values.new_zeros(n, h, 3, f)
    rates = last if method == "marginal" else hazards(last)
    for i in range(t):
        # Three mutually orthogonal normalized keys e_0, e_1, e_2.
        state = state + rates[:, i, None, :, None] * (values[:, i, :, None, :] - state)
    return state


def suffix(state, q, k, v, log_g, beta, start, h):
    keys = unit(k).repeat_interleave(2, dim=-2)
    query = unit(q).repeat_interleave(2, dim=-2)
    out = []
    for i in range(start, q.shape[1]):
        state = state * log_g[:, i, -h:].exp()[..., None, None]
        for j in range(3):
            key = keys[:, i, j, -h:, :, None]
            pred = (state * key).sum(-2)
            err = beta[:, i, j, -h:, None] * (v[:, i, j, -h:] - pred)
            state = state + key * err.unsqueeze(-2)
        out.append((state * query[:, i, -h:, :, None]).sum(-2) / math.sqrt(3))
    return out


class Hybrid:
    def __init__(self, values, last, query, method, clear):
        self.values = values
        self.last = last
        self.query = query
        self.method = method
        self.clear = clear

    def __call__(self, q, k, v, log_g, beta):
        # Full reference used here for parity. No inference-speed claim.
        base = recurrent(q, k, v, log_g, beta)
        _n, t, h, _ = self.values.shape
        self.state = update(self.values, self.last, self.method)
        read = (self.state * self.query[:, None, :, None]).sum(-2) / math.sqrt(3)
        carry = torch.zeros_like(self.state) if self.clear else self.state
        later = suffix(carry, q, k, v, log_g, beta, t + 1, h)
        tail = torch.stack([read, *later], 1)
        return torch.cat((base[:, :t], torch.cat((base[:, t:, :-h], tail), 2)), 1)


def run(net, x, values, last, query, method="write", clear=False):
    original = net.gdp
    step = Hybrid(values, last, query, method, clear)
    try:
        net.gdp = step
        h = net.layer(x, 0)
    finally:
        net.gdp = original
    return net.layer(h, 1), step.state


def plain(net, x):
    return net.layer(net.layer(x, 0), 1)


def compare(a, b):
    return {
        "err": float((a - b).abs().max()),
        "flips": int(((a > 0) != (b > 0)).sum()),
        "changed": int((a != b).sum()),
    }


def experiment(seed):
    g, _, net, head = r.init(seed)
    n = 128
    x = r.rand(g, n, 8, 8)
    tags = torch.randint(3, (n, 4), generator=g)
    query = F.one_hot(torch.randint(3, (n,), generator=g), 3).to(D)
    prev = plain(net, x) @ head
    generic = r.rand(g, n, 5, 8)
    bypass = plain(net, generic)
    w = r.rand(g, 8, 4)

    def calc(h, m="write", dirty=False, clear=False):
        z = tags.clone()
        if dirty:
            z[:, 1] = (z[:, 1] + 1) % 3
        mass = paths(z, x.new_full((n,), 0.625), x.new_full((n,), 0.75))[0]
        values = (x[:, :4] @ w).reshape(n, 4, 2, 2)[:, :, -h:]
        u, state = run(net, x, values, mass, query, m, clear)
        return state, u @ head

    rows = []
    for h in (1, 2):
        s, a = calc(h)
        t, b = calc(h, "direct")
        u, d = calc(h, dirty=True)
        _, c = calc(h, clear=True)
        for old, dirty in (((s, a), False), ((u, d), True), ((s, a), False)):
            assert all(
                torch.equal(v, z)
                for v, z in zip(old, calc(h, dirty=dirty), strict=True)
            )
        exact = compare(a[:, 4:], b[:, 4:])
        assert exact["err"] < 1e-10 and exact["flips"] == 0
        assert torch.allclose(s, t, atol=1e-12, rtol=0)
        assert torch.equal(plain(net, generic), bypass)
        rows.append(
            {
                "h": h,
                "exact": exact,
                "edit": compare(d[:, 4], a[:, 4]),
                "general": compare(prev[:, 5:], a[:, 5:]),
                "clear": compare(prev[:, 5:], c[:, 5:]),
            }
        )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            [experiment(s) for s in range(40301001, 40301007)],
            sort_keys=True,
            allow_nan=False,
        )
    )
