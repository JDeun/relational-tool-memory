"""MARTEN. Round certificates down and audit state rounding separately."""

import json

import rtm_repair_memodaydory_stoat as r
import torch

SEEDS = (1827101, 1827102, 1827103)
METHODS = ("fixed", "adaptive", "down", "halfmap")


def floor16(x):
    if not bool(torch.isfinite(x).all() and (x >= 0).all() and (x <= 16).all()):
        raise ValueError("radius outside [0,16]")
    y = x.half()
    y = torch.where(y.double() > x, torch.nextafter(y, torch.zeros_like(y)), y)
    if not bool((y.double() <= x).all()):
        raise ArithmeticError("radius rounded upward")
    return y


def store(base, kind):
    # Materialize without retaining slices of the full radius storage.
    if kind not in METHODS:
        raise ValueError("unknown layout")
    op = base.op.half() if kind == "halfmap" else base.op
    cuts = base.cuts
    if kind == "fixed":
        cuts = cuts[:, 3:4].clone()
    if kind in ("down", "halfmap"):
        cuts = floor16(cuts)
    return base._replace(cuts=cuts, op=op)


def memory(layout):
    return sum(
        x.numel() * x.element_size() for x in (layout.start, layout.op, layout.cuts)
    ) // len(layout.start)


def metrics(pred, oracle):
    mask = pred[0] != oracle[0]
    peak = torch.zeros(len(mask), dtype=torch.double)
    for p, q in zip(pred[1], oracle[1], strict=True):
        for a, b in zip(p, q, strict=True):
            peak = torch.maximum(peak, (a - b).abs().flatten(1).amax(1))
    if not bool(peak.isfinite().all()):
        raise ArithmeticError("nonfinite cache error")
    return {
        "token_errors": int(mask.sum()),
        "state_errors": int((peak > r.TOL).sum()),
        "max_abs": float(peak.max()),
    }


def trial(stack, base, prior, kind, direct):
    compressed = store(base, kind)
    old = compressed._replace(op=compressed.op.double(), cuts=compressed.cuts.double())
    delta = prior[-1].state - old.start
    size = delta.flatten(1).norm(dim=1)
    if kind == "fixed":
        cuts = torch.where(size < old.cuts[:, 0], 4, 16)
    else:
        cuts = r.earliest(size, old.cuts)
    tokens, cache, counts = r.replay(
        stack, old, prior, delta, direct, 4 if kind == "fixed" else "adaptive"
    )
    detail = {"bytes": memory(compressed), "cuts": cuts.tolist(), **counts}
    return (tokens, cache), detail


@torch.no_grad()
def evaluate():
    cases = []
    for seed in SEEDS:
        stack = r.l.t.make(seed)
        ref = {}
        for direct in (False, True):
            base = r.prepare(stack, seed, direct)
            for k in (1, 3):
                prior = r.prefill(stack, seed, k, direct)
                changed = (prior[-1].state - base.start).flatten(1).norm(dim=1) > r.TOL
                if bool(changed[224:].any()):
                    raise ArithmeticError("held tool changed")
                attempts = {
                    name: trial(stack, base, prior, name, direct) for name in METHODS
                }
                states, words = r.advance(
                    stack,
                    prior,
                    torch.full((len(changed),), 3, dtype=torch.long),
                    16,
                    direct,
                )
                target = (torch.stack(words, 1), states)
                first = r.l.first(base.tokens, target[0])
                if not direct:
                    ref[k] = target
                row = {
                    "seed": seed,
                    "direct": direct,
                    "flipped": k,
                    "first": first.tolist(),
                    "changed": changed.tolist(),
                    "direct_error": r.compare(target, ref[k]),
                    "methods": {},
                }
                for name, (pred, counts) in attempts.items():
                    row["methods"][name] = {**counts, **metrics(pred, target)}
                cases.append(row)
    return {"tol": r.TOL, "cases": cases}


if __name__ == "__main__":
    r.l.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
