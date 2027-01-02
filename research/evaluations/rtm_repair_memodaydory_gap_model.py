"""Opposite early writes and matched scalar corrections from paired endpoints."""

import torch
import torch.nn.functional as F


def paired_gap(x, w, mode, report=None):
    """Return opposite row updates, unscaled gaps and effective pair caps.

    The gap is measured before the feature transform. A direct map with two
    feature blocks also sees the unit contrast of the report endpoints.
    """
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or not x.numel()
        or x.shape[0] % 2
        or x.device.type != "cpu"
        or x.layout != torch.strided
        or x.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(x).all()
        or not isinstance(mode, str)
        or mode not in ("soft", "unit", "half")
    ):
        raise ValueError("Expected finite paired CPU states and a gap transform")
    if not isinstance(w, tuple) or len(w) != 3:
        raise ValueError("Expected a coefficient, basis and training scale")
    a, v, sigma = w
    d = x.shape[1]
    if (
        any(
            not isinstance(t, torch.Tensor)
            or t.device != x.device
            or t.layout != x.layout
            or t.dtype != x.dtype
            or not torch.isfinite(t).all()
            for t in (w if report is None else (*w, report))
        )
        or sigma.shape != (1,)
        or sigma.item() <= 0
        or (report is not None and report.shape != x.shape)
    ):
        raise ValueError("Invalid paired coefficients, scale or report endpoints")
    direct = a.shape == ((d if report is None else 2 * d) + 1, 1)
    if not (
        (direct and v.shape == (1, 1))
        or (report is None and a.shape == (d + 1, 4) and v.shape == (4, d))
    ):
        raise ValueError("Incompatible feature, rank or output dimensions")

    size = x.norm(dim=-1)
    if not torch.isfinite(size).all():
        raise ArithmeticError("Nonfinite endpoint magnitude")
    limit = 0.05 * torch.minimum(size[::2], size[1::2])
    u = F.normalize(x, dim=-1)
    diff = u[::2] - u[1::2]
    gap = diff.norm(dim=-1)
    if mode == "soft":
        features = diff / (gap.square() + (1 / 16) ** 2).sqrt()[:, None]
    elif mode == "unit":
        features = F.normalize(diff, dim=-1)
    else:
        features = diff / 2
    if report is not None:
        contrast = report[::2] - report[1::2]
        if not torch.isfinite(contrast.norm(dim=-1)).all():
            raise ArithmeticError("Nonfinite report contrast")
        features = torch.cat((features, F.normalize(contrast, dim=-1)), dim=-1)

    # Remove the constant feature before applying the frozen map. Clip once,
    # using the same limit for both members, then construct the exact opposite.
    step = features @ a[:-1]
    if direct:
        limit = limit * sigma
    else:
        step = step @ v
    length = step.norm(dim=-1)
    if not all(torch.isfinite(t).all() for t in (gap, limit, length)):
        raise ArithmeticError("Nonfinite paired write")
    scale = limit / torch.where(length > 0, length, torch.ones_like(length))
    clipped = step * scale.clamp_max(1)[:, None]
    delta = torch.stack((clipped, -clipped), dim=1).flatten(0, 1)
    return delta, gap, limit
