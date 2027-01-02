"""PRIMROSE. Screen gated tool actions with a shared uncertain denominator."""

import json
from collections import Counter

import rtm_repair_memodaydory_verbena as v
import torch

d = v.j.d
NETS = tuple(range(1794101, 1794105))
SEED = 1794301


def moments(n):
    rng = torch.Generator().manual_seed(SEED)
    p = torch.rand(n, 4, generator=rng, dtype=d.DT)
    p /= p.sum(-1, keepdim=True)
    return p @ p.new_tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


def probe(seed):
    stack = d.a.t.make(seed)
    words = stack.ctx.net.w["model.embed_tokens.weight"]
    prefix, *tail = d.inputs(seed + 100, d.BATCH, len(words))
    cache = d.a.initial(stack, d.BATCH)
    for ids in prefix.T:
        _, _, cache = d.advance(stack, cache, words[ids])
    taps, last, saved = d.advance(stack, cache, d.mix(words, *tail))
    return stack, d.direction(taps[0][2]), taps, last, saved


def screen(z, gate, code):
    """Compare unscaled numerators. Only the difference in fees uses the denominator."""
    u = z.bfloat16().abs()
    low = torch.nextafter(u, torch.zeros_like(u)).double()
    high = torch.nextafter(u, torch.full_like(u, torch.inf)).double()
    g = gate.abs()
    bad = (
        (u < torch.finfo(u.dtype).tiny)
        | (~torch.isfinite(high))
        | (g < torch.finfo(g.dtype).tiny)
        | (~torch.isfinite(g))
    ).any(-1)
    lo = (low + u.double()) * 0.5 / g
    hi = (high + u.double()) * 0.5 / g
    bad |= (~torch.isfinite(hi) | (lo <= 0)).any(-1)
    # The denominator must have positive sign after the signed gate is removed.
    bad |= (z[..., 3] > 0) != (gate[..., 3] > 0)
    picked = (code // 2).unsqueeze(-1)
    sign = (z > 0) == (gate > 0)
    bad |= sign.gather(-1, picked).squeeze(-1) != ((code % 2) == 1)
    idx = torch.arange(3, device=z.device)
    fee = ((picked != 0).double() - (idx != 0).double()) / 16
    penalty = fee * torch.where(fee > 0, hi[..., 3:], lo[..., 3:])
    margin = lo.gather(-1, picked) - hi[..., :3] - penalty
    ok = (idx == picked) | (margin > v.EPS * hi[..., 3:])
    return (
        bad | ~ok.all(-1) | (lo.gather(-1, picked) <= v.EPS * hi[..., 3:]).squeeze(-1)
    )


def audit(z, gate, m, f, expected):
    code, base, _, _, _ = v.recover(z, gate, True)
    flagged = screen(z, gate, code)
    before = code != expected
    out = code.clone()
    for i, k in flagged.nonzero().tolist():
        vals = v.j.h.scores(m[i].tolist(), f[k].tolist())
        out[i, k] = int(v.j.h.choice(vals)[0])
    return Counter(
        reads=code.numel(),
        raw_errors=int(before.sum()),
        old=int(base.sum()),
        new=int(flagged.sum()),
        new_only=int((flagged & ~base).sum()),
        old_errors=int((before & ~base).sum()),
        new_errors=int((out != expected).sum()),
    )


@torch.no_grad()
def evaluate():
    m = moments(256)
    counts = {k: Counter() for k in d.a.t.SITES}
    for seed in NETS:
        stack, f, taps, hidden, saved = probe(seed)
        # Fix the reference decisions before the internal reads.
        expected = torch.tensor(
            [list(map(int, v.j.h.predict(row, f.tolist())[0])) for row in m.tolist()]
        )
        for k, layer, tap in zip(d.a.t.SITES, stack.nets, taps, strict=True):
            z, gate = v.gated(layer, tap, taps[0][2], m)
            counts[k].update(audit(z, gate, m, f, expected))
        v.j.no_patch(stack, taps, hidden, saved)
    return {
        "nets": NETS,
        "seed": SEED,
        "contexts": d.BATCH * len(NETS),
        "laws": len(m),
        "sites": counts,
    }


if __name__ == "__main__":
    d.setup()
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
