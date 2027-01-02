"""MARMOT. Compose local layer-four replays with unchanged transitions."""

import json
from collections import Counter

import rtm_repair_memodaydory_tapir as t
import rtm_repair_memodaydory_zebu as z
import torch

TOL = 1e-10
g = t.g


def segments(positions, n):
    if not positions or any(i < 0 or i >= n for i in positions):
        raise ValueError("invalid edit coordinates")
    active = {j for i in positions for j in range(i, min(n, i + 4))}
    left = min(active)
    for i in range(left + 1, n):
        if (i in active) != (left in active):
            yield left, i - 1, left in active
            left = i
    yield left, n - 1, left in active


def transition(frames):
    s = frames[0].cache.state
    op = torch.eye(s.shape[-2], device=s.device, dtype=s.dtype).expand(
        *s.shape[:-1], s.shape[-2]
    )
    for f in frames:
        op = z.transport(op, f)
    return op


class Saved(dict):
    def __init__(self, positions, n):
        super().__init__()
        self.ops = {}
        self.positions = tuple(sorted(positions))
        self.n = n


def repair(stack, base, changes, method="map"):
    """Only corrected layer-four inputs are supplied. Same locations on withdrawal."""
    if method not in ("map", "stream"):
        raise ValueError("bad method")
    reuse = isinstance(base, Saved)
    if reuse and (base.positions != tuple(sorted(changes)) or method != "map"):
        raise ValueError("a saved transfer is specific to its original windows")
    n = base.n if reuse else len(base)
    result = Saved(changes, n)
    net = stack.nets[-1]
    for j in range(min(changes)):
        result[j] = base[j]
    for a, b, active in segments(changes, n):
        if active:
            prev = (
                result[a - 1].cache
                if a
                else t.t.expand(stack.prev[-1], len(changes[a]))
            )
            for j in range(a, b + 1):
                item = t.a.step(net, prev, changes[j] if j in changes else base[j].x)
                result[j] = item
                prev = item.cache
        else:
            earlier = result[a - 1].cache
            original = base[a - 1].cache
            if not torch.equal(earlier.tail, original.tail):
                raise ArithmeticError("convolution not reset")
            delta = earlier.state - original.state
            if method == "stream":
                for j in range(a, b + 1):
                    delta = z.transport(delta, base[j])
            else:
                op = base.ops[(a, b)] if reuse else transition(base[a : b + 1])
                result.ops[(a, b)] = op
                delta = op @ delta
            f = base[b]
            state = f.cache.state + delta
            h = g.emit(net, 4, f.x, f.u, f.q, state, Counter())
            result[b] = f._replace(cache=f.cache._replace(state=state), hidden=h)
    return result


def superposition(base, singles, target, j):
    original = base[j].cache.state
    estimate = original + sum(row[j].cache.state - original for row in singles)
    e = g.s.differences(estimate, target[j].cache.state)
    return {"max": float(e.max()), "nonadditive": int((e > TOL).sum())}


def check(stack, base, target, singles, positions):
    changes = {i: target[i].x for i in positions}
    spans = list(segments(positions, len(base)))
    result = {}
    for method in ("stream", "map"):
        got = repair(stack, base, changes, method)
        result[method] = {str(b): t.a.compare(got[b], target[b]) for _, b, _ in spans}
    endpoint = max(b for _, b, active in spans if active)
    return {
        "spans": spans,
        "checks": result,
        "at_last_window": superposition(base, singles, target, endpoint),
        "final": superposition(base, singles, target, -1),
    }


@torch.no_grad()
def evaluate():
    rows = []
    for seed in t.SEEDS:
        stack = t.t.make(seed)
        for layout in t.LAYOUTS:
            ids = t.tokens(seed, layout)
            base = t.drive(stack, ids, layout)
            singles = [t.drive(stack, ids, layout, (i,)) for i in range(3)]
            for edit in t.EDITS:
                target = t.drive(stack, ids, layout, edit)
                detail = check(
                    stack,
                    base,
                    target,
                    [singles[i] for i in edit],
                    [layout[i] for i in edit],
                )
                rows.append({"seed": seed, "layout": layout, "edit": edit, **detail})
    return {"tol": TOL, "cases": rows}


if __name__ == "__main__":
    t.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, allow_nan=False, separators=(",", ":"))
    )
