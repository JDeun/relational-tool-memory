"""TERBIUM. Edit only the oldest query taps, or evaluate the exact local offset."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_titanium as t
import torch
import torch.nn.functional as F

g = t.g
DT = t.DT
SEEDS = (1733401, 1733402, 1733403)


class Frame(NamedTuple):
    stack: object
    site: int
    word: torch.Tensor
    u: torch.Tensor
    state: torch.Tensor
    base: torch.Tensor
    gain: torch.Tensor


def frame(stack, site):
    if site not in t.SITES:
        raise ValueError("unknown linear attention layer")
    x = stack.ctx.net.w["model.embed_tokens.weight"][list(t.TOKENS)]
    for h, net, cache in zip(t.SITES, stack.nets, stack.prev, strict=True):
        prior = t.expand(cache, len(x))
        saved, u, r = g.project(net, prior, x, Counter())
        if h == site:
            weights = net.w[g.cache._MIX + "conv1d.weight"][-6:, 0]
            # Recover the pre-SiLU projection in exactly the original lag order.
            window = torch.cat((prior.tail[:, :, -6:], saved.tail[:, -1:, -6:]), 1)
            base = (window.transpose(1, 2) * weights).sum(-1)
            return Frame(stack, site, x, u, saved.state, base, weights[:, 0])
        x = g.emit(net, h, x, u, r, saved.state, Counter())
    raise ValueError("no such layer")


def query(f, delta, mode):
    effect = delta * f.gain
    if mode == "direct":
        return F.silu(f.base + effect)
    if mode == "tangent":
        p = f.base.sigmoid()
        return F.silu(f.base) + effect * p * (1 + f.base * (1 - p))
    raise ValueError("unknown control")


def predict(f, delta, mode="literal"):
    if delta.ndim != 3 or delta.shape[1:] != (4, 6) or delta.dtype != DT:
        raise ValueError("expected four candidate writes of width six")
    n = len(delta)
    x = f.word.repeat(n, 1)
    for h, net, cache in zip(t.SITES, f.stack.nets, f.stack.prev, strict=True):
        if h < f.site:
            continue
        prior = t.expand(cache, len(x))
        if h == f.site and mode != "literal":
            q = query(f, delta, mode).reshape(-1, 2, 3)
            x = g.emit(
                net, h, x, f.u.repeat(n, 1), q, f.state.repeat(n, 1, 1, 1), Counter()
            )
        else:
            if h == f.site:
                patch = F.pad(delta.reshape(-1, 1, 6), (42, 0, 0, 2))
                prior = prior._replace(tail=prior.tail + patch)
            saved, u, r = g.project(net, prior, x, Counter())
            x = g.emit(net, h, x, u, r, saved.state, Counter())
    return x.reshape(n, 4, 8)


def audit(seed):
    stack = t.make(seed)
    gen = torch.Generator().manual_seed(seed * 10 + 7)
    z = torch.randn(64, 1, 6, generator=gen, dtype=DT).expand(-1, 4, -1)
    direction = torch.randn(64, 4, 8, generator=gen, dtype=DT)
    rows = []
    for site in t.SITES:
        f = frame(stack, site)
        off = predict(f, torch.zeros_like(z))
        assert (off - t.baseline(stack)).abs().max() < 1e-10
        for scale in (1 / 16, 1, 4):
            delta = (z * scale).requires_grad_()
            data = {}
            for mode in ("literal", "direct", "tangent"):
                out = predict(f, delta, mode)
                grad = torch.autograd.grad((out * direction).sum(), delta)[0]
                data[mode] = (out.detach(), grad)
            y, j = data["literal"]

            def error(u, v):
                e = (u - v).abs().amax(dim=-1)
                if not torch.isfinite(e).all():
                    raise ArithmeticError("invalid projection")
                return {
                    "max": float(e.max()),
                    "changed": int((e > 1e-10).sum()),
                    "by_question": e.amax(0).tolist(),
                }

            row = {"site": site, "scale": scale, "off": error(y, off)}
            for mode in ("direct", "tangent"):
                u, v = data[mode]
                row[mode] = error(y, u)
                row[mode + "_vjp"] = error(j, v)
            assert row["direct"]["max"] <= 1e-10 and row["direct_vjp"]["max"] <= 1e-8
            rows.append(row)
    return {"seed": seed, "rows": rows}


if __name__ == "__main__":
    t.setup()
    print(json.dumps([audit(s) for s in SEEDS], sort_keys=True, allow_nan=False))
