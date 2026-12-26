"""VANILLA. Place five coordinates in directions that preserve two fixed reads."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_cilantro as c
import torch

DT = c.a.DT
TOL = 1e-8


def directions(op, n=5):
    _, s, v = torch.linalg.svd(op, full_matrices=True)
    free = v[int((s > 1e-10).sum()) :]
    if len(free) < n:
        raise ArithmeticError("too few independent directions")
    # Use canonical axes projected into the kernel, irrespective of SVD signs.
    proj = free.T @ free
    cols = []
    for _ in range(n):
        norm = proj.square().sum(0)
        idx = int((norm >= norm.max() - 1e-12).nonzero()[0, 0])
        vector = proj[:, idx] / norm[idx].sqrt()
        cols.append(vector)
        proj = proj - vector[:, None] * vector[None, :]
    return torch.stack(cols, 1)


def patch(base, axes, payload):
    return (payload - base @ axes) @ axes.T


def errors(x, y):
    z = (x - y).abs().amax(-1)
    if not torch.isfinite(z).all():
        raise ArithmeticError("nonfinite output")
    return {"max": z.max().item(), "changed": int((z > TOL).sum())}


@torch.no_grad()
def evaluate(row):
    seed, site = row["seed"], row["site"]
    stack = c.a.t.make(seed)
    op = c.operator(stack, site)
    pair = op["pair"]
    rank = int((torch.linalg.svdvals(pair) > 1e-10).sum())
    if rank != row["ranks"]["pair"]:
        raise ArithmeticError("rank changed")
    axes = directions(pair)
    rng = torch.Generator().manual_seed(seed * 100 + site)
    payload = torch.randn((32, 5), dtype=DT, generator=rng)
    blank = torch.zeros(32, 24, dtype=DT)
    tokens = (5, 6, 7)
    base, raw, hidden = c.trace(stack, site, tokens, blank)
    change = patch(base, axes, payload)
    saved, r1, h1 = c.trace(stack, site, tokens, change)
    # Read the selected coordinates from the resulting state only.
    recovery = errors(saved @ axes, payload)
    _, rb, hb = c.trace(stack, site, (5, 7), blank)
    _, r2, h2 = c.trace(stack, site, (5, 7), change)
    raw_err = [errors(r1[:, i], raw[:, i]) for i in range(3)] + [
        errors(r2[:, 1], rb[:, 1])
    ]
    hidden_err = [errors(h1[:, i], hidden[:, i]) for i in range(3)] + [
        errors(h2[:, 1], hb[:, 1])
    ]
    return {
        "seed": seed,
        "site": site,
        "recovery": recovery,
        "raw": raw_err,
        "hidden": hidden_err,
        "passed": not any(
            e["changed"] for e in [recovery, *raw_err[:2], *hidden_err[:2]]
        ),
        "kernel_error": float((pair @ axes).abs().max()),
        "orthogonality_error": float(
            (axes.T @ axes - torch.eye(5, dtype=DT)).abs().max()
        ),
    }


if __name__ == "__main__":
    c.a.t.setup()
    results = [evaluate(row) for row in json.loads(Path(sys.argv[1]).read_text())]
    print(json.dumps(results, sort_keys=True, allow_nan=False))
