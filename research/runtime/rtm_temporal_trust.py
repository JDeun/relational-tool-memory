"""A single-history decision to revert to the first forecast after a later observation."""

import torch

VIEWS = (
    "hidden",
    "preMLP",
    "coefficients",
    "bilinear",
    "sum",
    "relation",
    "records",
    "common",
)
WIDTH = 55


def eligible(due, later, query):
    if due.shape != query.shape or later.shape != query.shape or (query < due).any():
        raise ValueError("Queries must follow the check")
    return (later > due) & (query > later)


def normalize(x):
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    unit = torch.where(norm > 1e-12, x / norm.clamp_min(1e-12), 0.0)
    return torch.cat((x, unit), -1)


def contrast(grid):
    if grid.shape[-3:-1] != (2, 2):
        raise ValueError("Expected two time indices")
    return 0.5 * (
        (grid[..., 0, 0, :] - grid[..., 1, 0, :])
        - (grid[..., 0, 1, :] - grid[..., 1, 1, :])
    )


def controls(grid):
    if (
        grid.shape[-3:] != (2, 2, 16)
        or grid[..., 1:4].any()
        or grid[..., [9, 13, 14]].any()
    ):
        raise ValueError("Unmasked temporal evidence")
    if not torch.equal(grid[..., 0, :8], grid[..., 1, :8]) or not torch.equal(
        grid[..., 0, :, 8:], grid[..., 1, :, 8:]
    ):
        raise ValueError("Inconsistent record exchange")
    x = grid.tanh()
    causes = x[..., 4:7]
    relations = x[..., 8:]
    full = contrast((causes.unsqueeze(-1) * relations.unsqueeze(-2)).flatten(-2))
    scalar = contrast(causes.sum(-1, keepdim=True) * relations)
    rel = relations[..., 0, 1, :] - relations[..., 0, 0, :]
    a, b = grid[..., 0, 0, :], grid[..., 1, 1, :]
    return (
        normalize(full),
        normalize(scalar),
        normalize(rel),
        torch.cat((a, b, b - a), -1),
    )


def context(a, p, age, elapsed):
    anchor, first, age, elapsed = torch.broadcast_tensors(a, p, age, elapsed)
    if (elapsed <= 0).any() or (elapsed >= age).any():
        raise ValueError("Need two writes and a later query")
    delta = first - anchor
    return torch.stack(
        (
            torch.ones_like(anchor),
            first,
            anchor,
            delta,
            abs(delta),
            (age / 8).tanh(),
            (elapsed / 8).tanh(),
        ),
        -1,
    )


def designs(common, features):
    if common.shape[-1] != 7 or len(features) != len(VIEWS) - 1:
        raise ValueError("Unexpected arms")
    for f in (*features, common[..., :0]):
        z = torch.cat((common, f), -1)
        if z.shape[-1] > WIDTH:
            raise ValueError("Too many coordinates")
        yield torch.nn.functional.pad(z, (0, WIDTH - z.shape[-1]))


def rate(x, beta):
    if beta.shape != (WIDTH,) or x.shape[-1] != WIDTH:
        raise ValueError("Coefficient mismatch")
    y = (x @ beta).clamp(0, 1)
    if not torch.isfinite(y).all():
        raise ValueError("Nonfinite prediction")
    return y
