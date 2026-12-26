"""YAK. Read a protected two-column head through a temporary late decision."""

import json
import sys
from collections import Counter
from math import sqrt
from pathlib import Path

import rtm_repair_memodaydory_tahr as t
import torch

l = t.l
g = l.g
EPS = 1e-10


def score(events, w):
    if (
        events.ndim != 3
        or events.shape[1:] != (4, 2)
        or w.shape != events.shape[:2]
        or not bool((w > 0).all())
    ):
        raise ValueError("nonempty positive four-position weights required")
    total = (w[..., None] * events).sum(1)
    return (total - 0.5) / (1 + w.sum(1, keepdim=True))


def interval(y, axis):
    z = y.bfloat16().abs()
    hi = torch.nextafter(z, torch.full_like(z, torch.inf)).double()
    lo = torch.nextafter(z, torch.zeros_like(z)).double()
    bad = ((z < torch.finfo(z.dtype).tiny) | ~torch.isfinite(hi)).any(-1, keepdim=True)
    return torch.maximum(hi - z.double(), z.double() - lo) * 0.5 @ axis.abs(), bad


def temporary(state, decision):
    working = state.clone()
    working[:, 0] = 0
    working[:, 0, 0] = decision
    return working


def verify(net, base, decision, direct):
    u = net.norm(base.section) * net.w["model.layers.0.norm.weight"]
    state = temporary(base.cache.state, decision)
    hidden = g.emit(net, 4, base.section, u, base.query, state, Counter())
    q = g.s.unit(base.query).repeat_interleave(2, 1)
    raw, _ = g.o.read(base.cache.state, q, None, "clean")
    # Independent direct path. No temporary recurrent update.
    raw[:, 0] = q[:, 0, 0:1] * direct / sqrt(q.size(-1))
    direct_hidden = g.post(net, 4, base.section, base.gate, raw, Counter())
    weights = net.w[g.cache._MIX + "out_proj.weight"]
    axis = torch.linalg.solve(weights.T, torch.eye(8, dtype=l.DT)[:, :2])
    gain = net.w[g.cache._MIX + "norm.weight"][:2]
    direction = (base.query[:, 0, 0:1] * base.gate[:, :2] * gain).sign()
    precise = (hidden - base.section) @ axis
    rounded = hidden.bfloat16().double()
    low = (rounded - base.section) @ axis
    radius, bad = interval(rounded, axis)
    retry = bad | (direction == 0) | (low.abs() <= radius + EPS)
    ref = (
        net.norm((base.gate * raw.flatten(1)).reshape(len(raw), 2, 4))[:, 0, :2] * gain
    )
    discrepancies = {
        "decision": t.error(decision, direct),
        "hidden": t.error(hidden, direct_hidden),
        "projection": t.error(precise, ref),
    }
    if max(discrepancies.values()) > EPS or not bool(
        ((low - ref).abs() <= radius + EPS).all()
    ):
        raise ArithmeticError("reference or rounding bound")
    return (
        {
            "slot": decision,
            "fp64": precise * direction,
            "bf16": low * direction,
            "guarded": torch.where(retry, decision, low * direction),
        },
        retry,
        discrepancies,
    )


def compare(y, want):
    d = (y > 0) != want
    return {
        "bits": int(d.sum()),
        "pairs": int(d.any(-1).sum()),
        "columns": d.sum(0).tolist(),
    }


@torch.no_grad()
def run(data, elk, previous):
    ids = t.ids()
    w = 1 + torch.tensor(data["counts"], dtype=l.DT)[ids[:, -1] - 15]
    direct = score(torch.tensor(t.PAIRS, dtype=l.DT)[ids[:, :4] - 8], w)
    codes = torch.tensor([int(a) for a in elk["codes"]["direct"]])
    target = ((codes[:, None] >> torch.tensor([1, 0])) & 1).bool()
    if not torch.equal(direct > 0, target):
        raise ArithmeticError("wrong order or direct labels")
    nets = {}
    for seed in t.SEEDS:
        if not previous["nets"][str(seed)]["within_tolerance"]:
            raise ArithmeticError("parent calculation not validated")
        stack = l.m.t.make(seed)
        result = t.process(stack, ids)
        stored = result.cache.state.clone()
        decoded = t.decode(result.cache.state[:, 0])
        signs = 2 * (decoded > 0).double() - 1
        decision = score(signs, w)
        paths, retry, delta = verify(stack.nets[-1], result, decision, direct)
        if not torch.equal(stored, result.cache.state):
            raise ArithmeticError("destructive query")
        nets[str(seed)] = {
            "disagreement": {k: compare(v, target) for k, v in paths.items()},
            "max_abs": delta,
            "retry_bits": int(retry.sum()),
            "retry_rows": int(retry.any(-1).sum()),
            "min_margin": float(decision.abs().min()),
            "fp64_min_abs": float(paths["fp64"].abs().min()),
        }
    return {"rows_per_model": len(ids), "eps": EPS, "nets": nets}


if __name__ == "__main__":
    l.m.t.setup()
    print(
        json.dumps(
            run(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
