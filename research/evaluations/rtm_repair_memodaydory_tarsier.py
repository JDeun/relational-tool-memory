"""TARSIER. Precompute read directions for a fixed sequence after a single edit."""

import json
import math
from collections import Counter

import rtm_repair_memodaydory_zebu as z
import torch

TAPS = 4
TOL = 1e-10


def query(frame):
    q = frame.q
    heads = frame.cache.state.size(1)
    if heads % q.size(1):
        raise ValueError("query heads must divide value heads")
    return z.g.s.unit(q).repeat_interleave(heads // q.size(1), 1) / math.sqrt(
        q.size(-1)
    )


def directions(base):
    """Build A_j ... A_4 once, retaining only its transpose applied to q_j."""
    state = base.frames[TAPS - 1].cache.state
    n = state.size(-2)
    op = torch.eye(n, dtype=state.dtype, device=state.device).expand(
        *state.shape[:-1], n
    )
    out = []
    for frame in base.frames[TAPS:]:
        op = z.transport(op, frame)
        out.append((op * query(frame)[..., None]).sum(-2))
    return out


def hidden(stack, frame, delta, direction):
    """Use the original state read plus the transported effect before the gate."""
    if delta.shape != frame.cache.state.shape or direction.shape != delta.shape[:-1]:
        raise ValueError("incompatible read correction")
    raw = (frame.cache.state * query(frame)[..., None]).sum(-2)
    raw += (delta * direction[..., None]).sum(-2)
    net = stack.nets[-1]
    gate = torch.nn.functional.silu(net.linear(z.g.cache._MIX + "z_proj", frame.u))
    return z.g.post(net, 4, frame.x, gate, raw, Counter())


def start(stack, base, effect):
    import rtm_repair_memodaydory_lemur as l

    prev = l.initial(stack, len(base.ids))
    early = []
    for j in range(TAPS):
        prev, frame = l.step(stack, prev, base.ids[:, j], 2, effect if j == 0 else None)
        early.append(frame.hidden)
    last = base.frames[TAPS - 1].cache
    if not torch.equal(frame.cache.tail, last.tail):
        raise ArithmeticError("layer-four convolution has not rejoined")
    return early, frame.cache.state - last.state


def audit(l, stack, base, full, effect):
    if not torch.equal(base.ids, full.ids):
        raise ValueError("directions require fixed token inputs")
    dirs = directions(base)
    early, delta = start(stack, base, effect)
    outputs = early + [
        hidden(stack, f, delta, d)
        for f, d in zip(base.frames[TAPS:], dirs, strict=True)
    ]
    rows = []
    for j, (y, target) in enumerate(zip(outputs, full.frames, strict=True)):
        old = base.frames[j]
        adjoint_error = 0.0
        if j >= TAPS:
            direct = z.adjoint(query(old), base.frames[TAPS : j + 1])
            adjoint_error = z.error(dirs[j - TAPS], direct)
        choice = l.logits(stack, y).argmax(-1)
        row = {
            "hidden_error": z.error(y, target.hidden),
            "direction_error": adjoint_error,
            "choice_errors": int((choice != full.choices[:, j]).sum()),
            "changed_choices": int((base.choices[:, j] != full.choices[:, j]).sum()),
            "changed_hidden": int(
                (z.g.s.differences(old.hidden, target.hidden) > TOL).sum()
            ),
        }
        rows.append(row)
    return {
        "steps": rows,
        "direction_elements": sum(d.numel() for d in dirs),
        "max_abs": max(max(r["hidden_error"], r["direction_error"]) for r in rows),
        "choice_errors": sum(r["choice_errors"] for r in rows),
        "late_changes": sum(r["changed_choices"] for r in rows[TAPS:]),
    }


@torch.no_grad()
def evaluate():
    import rtm_repair_memodaydory_lemur as l

    l.t.setup()
    cases = {}
    for seed in l.SEEDS:
        stack = l.t.make(seed)
        base = l.drive(stack, 2, l.effects(seed))
        effect = l.effects(seed, edit=True)
        full = l.drive(stack, 2, effect, fixed=base.ids)
        cases[str(seed)] = audit(l, stack, base, full, effect)
    return {
        "tol": TOL,
        "taps": TAPS,
        "cases": cases,
        "ok": all(
            row["max_abs"] <= TOL and not row["choice_errors"] for row in cases.values()
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
