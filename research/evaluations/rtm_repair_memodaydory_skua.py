"""SKUA. Sufficient conditions for reusing sampled tokens after a read edit."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_stoat as r
import torch

l = r.l
SEEDS = (1834101, 1834102, 1834103)
TEMPS = (0.5, 1.5)
MODES = ("gumbel", "cdf")
EPS = 1e-10
CAP = 16.0
STEPS = 16


class Run(NamedTuple):
    tokens: torch.Tensor
    final: tuple
    greedy: torch.Tensor
    radii: dict
    op: torch.Tensor | None


def draws(seed, mode, n=256):
    if mode not in MODES:
        raise ValueError("unknown sampling")
    gumbel = mode == "gumbel"
    width = 32 if gumbel else 1
    rng = torch.Generator().manual_seed(seed + (300 if gumbel else 400))
    u = torch.rand((n, STEPS, width), dtype=l.t.DT, generator=rng)
    if not bool(((u > 0) & (u < 1)).all()):
        raise ArithmeticError("random table has endpoint")
    return -torch.log(-torch.log(u)) if gumbel else u


def sample(logits, noise):
    if logits.shape == noise.shape:
        return (logits + noise).argmax(1)
    if noise.shape != (len(logits), 1) or not bool(((noise > 0) & (noise < 1)).all()):
        raise ValueError("expected one uniform per row")
    cumulative = logits.softmax(1).cumsum(1)
    return (cumulative[:, :-1] <= noise).sum(1)


def ratio(gap, slope):
    if not bool((slope >= 0).all()):
        raise ArithmeticError("invalid slope")
    margin = gap - EPS
    cut = margin / torch.where(slope == 0, 1, slope)
    cut = torch.where((slope == 0) & (margin > 0), CAP, cut)
    out = cut.amin(1).clamp(0, CAP)
    if not bool(torch.isfinite(out).all()):
        raise ArithmeticError("invalid radius")
    return out


def slopes(stack, frame, op, temp):
    """Per rival, bound the temperature-scaled difference of two logits."""
    net = stack.nets[-1]
    prefix = l.g.cache._MIX
    query = r.t.query(frame)
    direction = (op * query[..., None]).sum(-2)
    n = len(query)
    gate = torch.nn.functional.silu(net.linear(prefix + "z_proj", frame.u))
    raw = (frame.cache.state * query[..., None]).sum(-2)
    groups = (raw.flatten(1) * gate).reshape(n, 2, 4)
    eps = net.c["rms_norm_eps"]
    rms = (groups.square().mean(-1) + eps).sqrt()
    head = direction.norm(dim=-1) * gate.abs().reshape(n, 4, 2).amax(-1)
    scale = 2 * head.reshape(n, 2, 2).amax(-1) / (rms + math.sqrt(eps))
    matrix = (
        stack.ctx.net.w[l.EMBED]
        @ net.w[prefix + "out_proj.weight"]
        * net.w[prefix + "norm.weight"]
    ) / temp
    pair = (matrix[:, None] - matrix[None]).reshape(32, 32, 2, 4)
    return (
        (scale.square() @ pair.square().sum(-1).flatten(0, 1).T)
        .sqrt()
        .reshape(n, 32, 32)
    )


def maximum(z, bound):
    row = torch.arange(len(z))
    winner = z.argmax(1)
    gap = z[row, winner, None] - z
    gap[row, winner] = torch.inf
    return ratio(gap, bound[row, winner]), ratio(gap, bound.amax((1, 2))[:, None])


def quantile(z, u, word, bound):
    # Each change in log odds lies between the extreme cross-boundary
    # changes of logit differences. Only the two adjacent boundaries matter.
    index = torch.arange(z.size(1))
    left = index[None, None, :] < (word[:, None, None] + torch.arange(2)[None, :, None])
    a = torch.logsumexp(z[:, None].masked_fill(~left, -torch.inf), -1)
    b = torch.logsumexp(z[:, None].masked_fill(left, -torch.inf), -1)
    gap = (a - b - torch.logit(u)) * z.new_tensor([-1, 1])
    mask = left[:, :, :, None] & (~left[:, :, None, :])
    slope = bound[:, None].masked_fill(~mask, 0).amax((2, 3))
    return ratio(gap, slope), ratio(gap, bound.amax((1, 2))[:, None])


def path(stack, prior, noise, temp, direct, prepare=False):
    n = len(noise)
    cache = prior
    word = torch.full((n,), 3, dtype=torch.long)
    tokens = []
    winners = []
    radii = {"sample": [], "common": [], "greedy": []}
    op = None
    if prepare:
        op = torch.eye(3, dtype=l.t.DT).expand(n, 4, 3, 3)
    for j in range(STEPS):
        cache, frame = l.step(stack, cache, word, 2, None, direct)
        z = l.logits(stack, frame.hidden) / temp
        u = noise[:, j]
        word = sample(z, u)
        tokens.append(word)
        winners.append(z.argmax(1))
        if prepare:
            op = r.z.transport(op, frame)
            bound = slopes(stack, frame, op, temp)
            greedy, _ = maximum(z, bound)
            if u.shape == z.shape:
                safe, common = maximum(z + u, bound)
            else:
                safe, common = quantile(z, u, word, bound)
            if bool((common > safe + EPS).any()):
                raise ArithmeticError("uniform slope should not improve")
            for k, v in zip(radii, (safe, common, greedy), strict=True):
                radii[k].append(v)
    return Run(
        torch.stack(tokens, 1),
        cache,
        torch.stack(winners, 1),
        {k: torch.stack(v, 1) for k, v in radii.items() if v},
        op,
    )


def compare(a, b):
    return r.compare((a.tokens, a.final), (b.tokens, b.final))


def audit(base, edited, norm):
    first = l.first(base.tokens, edited.tokens)
    if bool((first[224:] != STEPS).any()):
        raise ArithmeticError("unrelated tool")
    j = torch.arange(STEPS)
    same_input = j <= first[:, None]
    first_diff = j == first[:, None]
    greedy_same = base.greedy == edited.greedy
    out = {}
    for name, rows in (
        ("target", torch.arange(len(first)) < 224),
        ("changed", norm > EPS),
    ):
        eligible = same_input & rows[:, None]
        different = first_diff & rows[:, None]
        data = {
            "rows": int(rows.sum()),
            "eligible": int(eligible.sum()),
            "changed": int(different.sum()),
            "later": int(different[:, 1:].sum()),
            "same_top_at_branch": int((different & greedy_same).sum()),
            "first": torch.bincount(first[rows], minlength=STEPS + 1).tolist(),
        }
        for rule, rad in base.radii.items():
            ok = eligible & (norm[:, None] < rad)
            unsafe = ok & different
            if rule != "greedy" and unsafe.any():
                raise ArithmeticError("branch certified")
            if rule == "greedy" and (ok & ~greedy_same).any():
                raise ArithmeticError("wrong raw winner")
            data[rule] = {"certified": int(ok.sum()), "unsafe": int(unsafe.sum())}
        out[name] = data
    return out


@torch.no_grad()
def evaluate():
    cases = []
    for seed in SEEDS:
        stack = l.t.make(seed)
        for mode in MODES:
            noise = draws(seed, mode)
            for temp in TEMPS:
                record = {"seed": seed, "mode": mode, "temp": temp}
                for direct in (False, True):
                    orig = r.prefill(stack, seed, 0, direct)
                    new = r.prefill(stack, seed, 3, direct)
                    norm = (orig[-1].state - new[-1].state).flatten(1).norm(dim=-1)
                    base = path(stack, orig, noise, temp, direct, True)
                    edit = path(stack, new, noise, temp, direct)
                    record["direct" if direct else "matrix"] = audit(base, edit, norm)
                    if not direct:
                        refold, refnew = base, edit
                    else:
                        record["max_abs"] = max(
                            compare(base, refold), compare(edit, refnew)
                        )
                cases.append(record)
    return {"cases": cases, "tol": EPS}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
