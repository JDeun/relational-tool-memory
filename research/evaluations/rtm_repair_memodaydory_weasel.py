"""WEASEL. Bound all rival margins in a single pass over the original read."""

import json
import math
from statistics import median

import rtm_repair_memodaydory_lemur as l
import rtm_repair_memodaydory_mink as m
import rtm_repair_memodaydory_shrew as s
import torch

SEEDS = (1826101, 1826102, 1826103)
CAP = 16.0
EPS = 1e-10


def solve(group, coeff, gap, projection, eps):
    """Return sufficient radii. Certify only for a strictly smaller norm."""
    if eps <= 0:
        raise ValueError("expected positive RMS epsilon")
    # Append sqrt(d * eps) before normalizing. The changed vector's RMS
    # denominator is at least sqrt(eps), regardless of the size of the edit.
    rms = (group.square().mean(-1) + eps).sqrt()
    scale = 2 * coeff / (rms + math.sqrt(eps))
    # The group perturbations involve disjoint blocks of the edited matrix.
    # Cauchy-Schwarz thus charges its Frobenius norm just once per rival.
    slope = (projection * scale[:, None]).norm(dim=-1)
    margin = gap - EPS
    # Even a zero slope cannot certify a tied or numerically unresolved gap.
    cut = margin / torch.where(slope == 0, 1, slope)
    cut = torch.where((slope == 0) & (margin > 0), CAP, cut)
    result = cut.amin(1).clamp(0, CAP)
    if not bool(torch.isfinite(result).all()):
        raise ArithmeticError("nonfinite radius")
    return result


def radius(stack, frame, direction):
    net = stack.nets[-1]
    prefix = l.g.cache._MIX
    n = len(frame.x)
    gate = torch.nn.functional.silu(net.linear(prefix + "z_proj", frame.u))
    raw = (frame.cache.state * m.t.query(frame)[..., None]).sum(-2)
    group = (raw.flatten(1) * gate).reshape(n, 2, 4)
    head = direction.norm(dim=-1) * gate.abs().reshape(n, 4, 2).amax(-1)
    coeff = head.reshape(n, 2, 2).amax(-1)
    matrix = (
        stack.ctx.net.w[l.EMBED]
        @ net.w[prefix + "out_proj.weight"]
        * net.w[prefix + "norm.weight"]
    )
    scores = l.logits(stack, frame.hidden)
    winner = scores.argmax(1)
    gap = scores.gather(1, winner[:, None]) - scores
    gap.scatter_(1, winner[:, None], torch.inf)
    projection = (
        (matrix[winner][:, None] - matrix[None]).reshape(n, -1, 2, 4).norm(dim=-1)
    )
    return solve(group, coeff, gap, projection, net.c["rms_norm_eps"])


def stats(values):
    nums = values.flatten().tolist()
    return {
        "min": min(nums),
        "median": median(nums),
        "mean": math.fsum(nums) / len(nums),
        "max": max(nums),
        "zero": nums.count(0),
        "cap": nums.count(CAP),
    }


def compare(closed, bisected):
    if closed.shape != bisected.shape or not closed.numel():
        raise ValueError("expected matched nonempty radii")
    return {
        "n": closed.numel(),
        "closed": stats(closed),
        "bisected": stats(bisected),
        "closed_larger": int((closed > bisected).sum()),
        "bisected_larger": int((bisected > closed).sum()),
        "equal": int((closed == bisected).sum()),
    }


def summarize(closed, bisected):
    return {
        "all": compare(closed, bisected),
        "per_step": {
            str(j + s.START): compare(closed[:, j], bisected[:, j])
            for j in range(closed.size(1))
        },
        "suffix_min": {
            str(b): compare(closed[:, b:].amin(1), bisected[:, b:].amin(1))
            for b in (0, 1, 2, 4, 8)
        },
    }


@torch.no_grad()
def evaluate():
    cases = {}
    all_closed, all_bisected = [], []
    for seed in SEEDS:
        stack = l.t.make(seed)
        base = s.drive(stack, seed, 0)
        plan = m.prepare(stack, base)
        closed = torch.stack(
            [
                radius(stack, frame, direction)
                for frame, direction in zip(
                    base.frames[s.START :], plan.directions, strict=True
                )
            ],
            1,
        )
        cases[str(seed)] = summarize(closed, plan.radii)
        all_closed.append(closed)
        all_bisected.append(plan.radii)
    return {
        "eps": EPS,
        "cap": CAP,
        "rows_per_seed": 256,
        "passes_per_row_step": {"closed": 1, "bisected": 32},
        "rival_slots_per_pass": 32,
        "nonwinner_slots": 31,
        "cases": cases,
        "summary": summarize(torch.cat(all_closed), torch.cat(all_bisected)),
    }


if __name__ == "__main__":
    l.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
