"""CORAL. Exact minimum norm writes with protected recurrent reads."""

import json
import math
from fractions import Fraction as Q
from types import SimpleNamespace

import rtm_repair_memodaydory_quartz as q
import torch

SEEDS = (1684101, 1684102, 1684103)


def dot(v, w):
    return sum(x * y for x, y in zip(v, w, strict=True))


def residual(row, basis):
    v = tuple(map(Q, row))
    for axis in basis:
        scale = dot(v, axis) / dot(axis, axis)
        v = tuple(x - scale * u for x, u in zip(v, axis, strict=True))
    return v


def solve(target, protected):
    """Orthogonalize in exact arithmetic, including dependent constraints."""
    basis = []
    for row in protected:
        v = residual(row, basis)
        if any(v):
            basis.append(v)
    normal = residual(target, basis)
    scale = dot(normal, normal)
    if not scale:
        return len(basis), None
    # Cauchy-Schwarz is tight only on the residual ray.
    vector = tuple(x / scale for x in normal)
    if dot(vector, tuple(map(Q, target))) != 1 or any(
        dot(vector, tuple(map(Q, row))) for row in protected
    ):
        raise ArithmeticError("constraints")
    if dot(vector, vector) * scale != 1:
        raise ArithmeticError("minimum norm")
    return len(basis), vector


@torch.no_grad()
def directions(seed, j):
    if j not in range(4):
        raise ValueError("expected 0..3 protected reads")
    ctx = q.context(seed, 1)
    base = SimpleNamespace(second=ctx.net, previous=ctx.mem.previous, mem=ctx.mem)
    vocab = ctx.net.w["model.embed_tokens.weight"]
    rows = [q.resolve(base, vocab[i : i + 1]).direction[0] for i in range(4, 5 + j)]
    if not torch.equal(rows[0], ctx.mem.direction[0]):
        raise ArithmeticError("target direction")
    return torch.stack(rows).transpose(0, 1).tolist()


def axes(seed, j):
    out = []
    for target, *others in directions(seed, j):
        _, v = solve(target, others)
        if v is None:
            raise ValueError("no write satisfies these reads")
        out.append(list(map(float, v)))
    return torch.tensor(out, dtype=torch.float64)


def profile(seed):
    records = []
    for head, (target, *others) in enumerate(directions(seed, 3)):
        base = tuple(map(Q, target))
        for j in range(4):
            rank, vector = solve(target, others[:j])
            item = {"head": head, "j": j, "rank": rank, "feasible": vector is not None}
            if vector is not None:
                norm2 = dot(vector, vector)
                ratio2 = norm2 * dot(base, base)
                if ratio2 < 1:
                    raise ArithmeticError("norm smaller than unconstrained")
                item.update(
                    norm2=float(norm2),
                    exact_norm2=str(norm2),
                    ratio=math.sqrt(ratio2),
                    exact_ratio2=str(ratio2),
                )
            records.append(item)
    return {"seed": seed, "rows": records}


if __name__ == "__main__":
    q.u.setup()
    print(
        json.dumps([profile(seed) for seed in SEEDS], sort_keys=True, allow_nan=False)
    )
