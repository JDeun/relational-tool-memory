"""PIER. Synthetic equality check for grouped Dory output and a ReLU² block."""

import json
import math

import torch
from torch.nn import functional as F

EPS = 1e-5


def rms(x):
    return torch.sqrt(x.square().mean(-1, keepdim=True) + EPS)


class Example:
    def __init__(self, seed, n):
        rng = torch.Generator().manual_seed(seed)

        def r(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64)

        self.raw = r(n, 3, 16)
        self.gate = F.silu(r(n, 3, 16))
        self.change = r(n, 4)
        self.x = r(n, 40)
        self.scale = r(3, 16)
        self.out = r(40, 48) / math.sqrt(48)
        self.bo = r(40)
        self.weight = r(40)
        self.up = r(56, 40) / math.sqrt(40)
        self.bu = r(56)
        self.down = r(40, 56) / math.sqrt(56)
        self.bd = r(40)
        self.w = r(40) / math.sqrt(40)
        self.c = r(1)

    def full(self, dv):
        heads = self.raw.clone()
        heads[:, 0, :4] += dv
        gated = heads * self.gate
        group = self.scale * (gated / rms(gated))
        y = self.x + F.linear(group.flatten(1), self.out, self.bo)
        h = F.linear(self.weight * (y / rms(y)), self.up, self.bu)
        last = y + F.linear(h.relu().square(), self.down, self.bd)
        return last @ self.w + self.c

    def prepare(self):
        all_heads = self.raw * self.gate
        base = all_heads[:, 1:]
        other = (base / rms(base)) * self.scale[1:]
        x = self.x + F.linear(other.flatten(1), self.out[:, 16:], self.bo)
        d = self.out[:, :16] * self.scale[0]
        a = self.up * self.weight
        w = self.w
        z = all_heads[:, 0]
        ref = x + (z / rms(z)) @ d.T
        self.cached = (
            z,
            rms(z),
            rms(ref),
            x.square().sum(1, keepdim=True),
            x @ d,
            d.T @ d,
            x @ a.T,
            a @ d,
            x @ w + self.bd @ w + self.c,
            d.T @ w,
            w @ self.down,
        )

    def folded(self, dv, freeze=None):
        z, r7, r8, xx, xd, dd, ax, ad, base, dw, last = self.cached
        changed = z.clone()
        changed[:, :4] += dv * self.gate[:, 0, :4]
        u = changed / (r7 if freeze == 7 else rms(changed))
        y2 = xx + (u * (2 * xd + u @ dd)).sum(1, keepdim=True)
        denom = r8 if freeze == 8 else (y2 / 40 + EPS).sqrt()
        h = (ax + u @ ad.T) / denom + self.bu
        return base + u @ dw + h.relu().square() @ last


def same(a, b):
    return torch.equal(a.view(torch.int64), b.view(torch.int64))


def audit(seed, n):
    e = Example(seed, n)
    e.prepare()
    zero = torch.zeros_like(e.change)
    record = {
        "changes": 2 * n,
        "maxError": 0.0,
        "disagree": 0,
        "freeze7": 0,
        "freeze8": 0,
    }

    def trial(fn):
        return [fn(x) for x in (zero, e.change, -e.change, zero, e.change)]

    full, folded = trial(e.full), trial(e.folded)
    record["restored"] = all(
        same(y[0], y[3]) and same(y[1], y[4]) for y in (full, folded)
    )
    record["maxError"] = max(
        float((x - y).abs().max()) for x, y in zip(full, folded, strict=True)
    )
    for i, shift in enumerate((e.change, -e.change), 1):
        ref = (full[i] - full[0]).sign()
        record["disagree"] += int((ref != (folded[i] - folded[0]).sign()).sum())
        for layer in (7, 8):
            z = e.folded(shift, layer) - e.folded(zero, layer)
            record["freeze" + str(layer)] += int((ref * z < 0).sum())
    record["passed"] = (
        record["maxError"] <= 1e-10 and not record["disagree"] and record["restored"]
    )
    return record


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(
        json.dumps(
            {s: audit(s, 64) for s in range(992421, 992429)},
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
