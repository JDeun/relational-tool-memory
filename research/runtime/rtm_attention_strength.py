"""Modulate the relation write before the frozen attention transform."""

import torch


def confidence(rows):
    if rows.ndim != 3 or rows.shape[1:] != (2, 8) or not rows.is_floating_point():
        raise ValueError("Expected two eight-dimensional writes")
    masses = rows[:, 0, 4:7]
    if not (
        torch.isfinite(rows).all()
        and (masses >= -1e-12).all()
        and (masses.sum(1) <= 1 + 1e-12).all()
    ):
        raise ValueError("Invalid cause mass")
    top = masses.topk(2, dim=1).values
    return (top[:, 0] - top[:, 1]).clamp(0, 1)


def modulate(writes, strength):
    if (
        writes.ndim != 3
        or writes.shape[1:] != (8, 2)
        or strength.shape != (len(writes),)
    ):
        raise ValueError("Expected one scalar per memory pair")
    if not (torch.isfinite(writes).all() and ((strength >= 0) & (strength <= 1)).all()):
        raise ValueError("Invalid memory or strength")
    return torch.stack((writes[..., 0], writes[..., 1] * strength[:, None]), dim=-1)
