"""FOXGLOVE. Compare rounded score storage with and without gated normalization."""

import json
from collections import Counter

import rtm_repair_memodaydory_primrose as p
import torch

v = p.v
d = p.d
NETS = tuple(range(1795101, 1795105))
SEED = 1795301


def moments(n):
    rng = torch.Generator().manual_seed(SEED)
    p = torch.rand(n, 4, generator=rng, dtype=d.DT)
    p /= p.sum(-1, keepdim=True)
    return p @ p.new_tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


def screen(z, gate, code, direct=False):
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
    if direct:
        lo[..., 3] = hi[..., 3] = 1.0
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
    ok = (idx == picked) | (margin > 2 * v.EPS * hi[..., 3:])
    return (
        bad | ~ok.all(-1) | (lo.gather(-1, picked) <= v.EPS * hi[..., 3:]).squeeze(-1)
    )


def audit(z, gate, m, f, expected, truth, direct=False):
    precise = v.recover(z, gate, False)[3]
    error = float((precise - truth).abs().max())
    if not error <= v.EPS:
        raise ArithmeticError("uncertified unrounded scores")
    rounded = z.bfloat16().double()
    code = v.recover(rounded, gate, True)[0]
    mask = screen(rounded, gate, code, direct)
    out = code.clone()
    for i, k in mask.nonzero().tolist():
        vals = v.j.h.scores(m[i].tolist(), f[k].tolist())
        out[i, k] = int(v.j.h.choice(vals)[0])
    return Counter(
        reads=code.numel(),
        raw_errors=int((code != expected).sum()),
        fallback=int(mask.sum()),
        errors=int((out != expected).sum()),
    ), error


@torch.no_grad()
def evaluate():
    m = moments(256)
    counts = {k: Counter() for k in ["direct", "0", "2", "4"]}
    peak = {k: 0.0 for k in counts}
    for seed in NETS:
        stack, f, taps, hidden, saved = p.probe(seed)
        values = [[v.j.h.scores(row, q) for q in f.tolist()] for row in m.tolist()]
        truth = torch.tensor(values, dtype=d.DT)
        expected = torch.tensor(
            [[int(v.j.h.choice(u)[0]) for u in row] for row in values]
        )
        direct = v.j.columns(m) @ f.T
        scores = direct.transpose(1, 2)
        # Supply an implicit unit denominator for the shared audit code.
        z = torch.cat((scores, torch.ones_like(scores[..., :1])), dim=-1)
        summary, err = audit(z, torch.ones_like(z), m, f, expected, truth, True)
        counts["direct"].update(summary)
        peak["direct"] = max(peak["direct"], err)
        for k, layer, tap in zip(d.a.t.SITES, stack.nets, taps, strict=True):
            z, gate = v.gated(layer, tap, taps[0][2], m)
            summary, err = audit(z, gate, m, f, expected, truth)
            counts[str(k)].update(summary)
            peak[str(k)] = max(peak[str(k)], err)
        v.j.no_patch(stack, taps, hidden, saved)
    return {"nets": NETS, "seed": SEED, "counts": counts, "max_error": peak}


if __name__ == "__main__":
    d.setup()
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
