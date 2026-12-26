"""MINK. Can one radius stand in for all later greedy decisions?"""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_coati as c
import rtm_repair_memodaydory_lemur as l
import rtm_repair_memodaydory_shrew as s
import rtm_repair_memodaydory_tarsier as t
import rtm_repair_memodaydory_zebu as z
import torch


class Plan(NamedTuple):
    maps: list
    directions: list
    radii: torch.Tensor


def solve(group, coeff, first_margin, projection, eps):
    """Safe side of the scalar cut. A zero radius is never accepted."""
    n = len(group)
    low = group.new_zeros(n)
    high = low + 16
    for _ in range(32):
        mid = (low + high) * 0.5
        width = c.rms_enclosure(group, coeff * mid[:, None], eps)
        loss = (projection * width[:, None]).sum(-1)
        ok = (first_margin > loss + c.EPS).all(1)
        low = torch.where(ok, mid, low)
        high = torch.where(ok, high, mid)
    return low


def radius(stack, frame, direction):
    net = stack.nets[-1]
    p = l.g.cache._MIX
    raw = (frame.cache.state * t.query(frame)[..., None]).sum(-2)
    gate = torch.nn.functional.silu(net.linear(p + "z_proj", frame.u))
    group = (raw.flatten(1) * gate).reshape(len(gate), 2, 4)
    head = direction.norm(dim=-1) * gate.reshape(len(gate), 4, 2).abs().amax(-1)
    # Operator on a pair of heads is block diagonal, with disjoint inputs.
    coeff = head.reshape(len(gate), 2, 2).amax(-1)
    matrix = (
        stack.ctx.net.w[l.EMBED]
        @ net.w[p + "out_proj.weight"]
        * net.w[p + "norm.weight"]
    )
    scores = l.logits(stack, frame.hidden)
    win = scores.argmax(1)
    gap = scores.gather(1, win[:, None]) - scores
    gap.scatter_(1, win[:, None], torch.inf)
    proj = (
        (matrix[win][:, None] - matrix[None]).reshape(len(group), 32, 2, 4).norm(dim=-1)
    )
    return solve(group, coeff, gap, proj, net.c["rms_norm_eps"])


def prepare(stack, base):
    maps, dirs, radii = [], [], []
    state = base.frames[3].cache.state
    op = torch.eye(3, dtype=state.dtype, device=state.device).expand(
        *state.shape[:-1], 3
    )
    for f in base.frames[4:]:
        op = z.transport(op, f)
        maps.append(op)
        p = (op * t.query(f)[..., None]).sum(-2)
        dirs.append(p)
        radii.append(radius(stack, f, p))
    return Plan(maps, dirs, torch.stack(radii, 1))


def initial_delta(stack, base, effect, direct):
    prev = l.initial(stack, len(base.ids))
    for j in range(4):
        prev, f = l.step(
            stack, prev, base.ids[:, j], 2, effect if j == 0 else None, direct
        )
    if not torch.equal(f.cache.tail, base.frames[3].cache.tail):
        raise ArithmeticError("invalid transfer past token three")
    return f.cache.state - base.frames[3].cache.state


def locate(stack, base, effect, prepared, method="all", direct=False):
    delta = initial_delta(stack, base, effect, direct)
    norm = delta.flatten(1).norm(dim=1)
    ends = prepared.radii.amin(1)
    safe = norm < ends
    splits = torch.full_like(base.choices[:, 0], 20)
    words = base.choices[:, -1].clone()
    counts = {"whole": int(safe.sum()), "eligible": 0, "certified": 0, "revisited": 0}
    for k, p in enumerate(prepared.directions):
        j = k + 4
        f = base.frames[j]
        active = splits == 20
        if method == "all":
            ok = safe
        elif method == "each":
            ok = norm < prepared.radii[:, k]
        elif method == "heads":
            ok = c.bound(stack, f, delta.norm(dim=(-1, -2)) * p.norm(dim=-1))
        else:
            raise ValueError("unknown certificate")
        revisit = active & ~ok
        counts["eligible"] += int(active.sum())
        counts["certified"] += int((active & ok).sum())
        counts["revisited"] += int(revisit.sum())
        if not bool(revisit.any()):
            continue
        hidden = t.hidden(stack, c.selected(f, revisit), delta[revisit], p[revisit])
        chosen = l.logits(stack, hidden).argmax(1)
        changed = chosen != base.choices[revisit, j]
        idx = revisit.nonzero().flatten()[changed]
        splits[idx] = j
        words[idx] = chosen[changed]
    return splits, words, delta, counts


@torch.no_grad()
def trial(seed):
    stack = l.t.make(seed)
    base = s.drive(stack, seed)
    plan = prepare(stack, base)
    edits = {}
    for n in (2, 4):
        predicted = {
            m: locate(stack, base, s.effects(seed, n), plan, m)
            for m in ("all", "each", "heads")
        }
        full = s.drive(stack, seed, n)
        first = l.first(base.choices, full.choices)
        word = full.choices.gather(1, first.clamp(max=19)[:, None]).flatten()
        scores = {}
        for method, (split, token, delta, counts) in predicted.items():
            wrong = (split != first) | (word != token)
            scores[method] = {
                **counts,
                "miss": int(wrong.sum()),
                "reread_same": counts["revisited"] - int((first < 20).sum()),
            }
            if bool(wrong.any()):
                raise ArithmeticError("unsafe certificate")
        edits[n] = {
            "stats": scores,
            "changed": int((first < 20).sum()),
            "first": torch.bincount(first, minlength=21).tolist(),
            "nonzero_delta": int((delta.flatten(1).norm(dim=-1) > c.EPS).sum()),
        }
    return {"seed": seed, "edits": edits}


if __name__ == "__main__":
    l.t.setup()
    print(
        json.dumps(
            {"eps": c.EPS, "cases": [trial(seed) for seed in s.SEEDS]},
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
