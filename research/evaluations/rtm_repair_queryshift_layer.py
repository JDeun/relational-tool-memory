"""Change a query marker using paired evidence orthogonal to the answer axis."""

import torch


def _dot(x, y):
    return (x * y).sum(dim=-1, keepdim=True)


def shift(hidden, signs, variant, d, axis, polarity):
    """Return the edited query and the two projections before the edit."""
    if (
        not isinstance(hidden, torch.Tensor)
        or hidden.dtype != torch.float32
        or hidden.ndim != 3
        or hidden.shape[1] != 5
        or not hidden.numel()
        or type(polarity) is not int
        or polarity not in (-1, 0, 1)
        or not all(
            isinstance(t, torch.Tensor)
            and t.device == hidden.device
            and not t.is_complex()
            and t.dtype != torch.bool
            for t in (signs, variant, d, axis)
        )
    ):
        raise ValueError("Expected FP32 marker states and real tensors on one device")
    batch, _, width = hidden.shape
    if (
        signs.shape != (batch, 4)
        or variant.shape != (batch, 4)
        or d.shape != (batch,)
        or axis.shape != (width,)
    ):
        raise ValueError("Invalid marker, relation or answer dimensions")

    x = hidden.double()
    lengths = x.norm(dim=-1, keepdim=True)
    direction = axis.double()
    membership = variant[:, None, :] == torch.arange(2, device=x.device)[None, :, None]
    weights = membership * signs[:, None, :].double() * 0.5
    valid = (
        torch.isfinite(lengths).all()
        & (lengths > 0).all()
        & (signs.double().abs() == 1).all()
        & (membership.sum(dim=-1) == 2).all()
        & (weights.sum(dim=-1) == 0).all()
        & (d.double().abs() <= 1).all()
        & (
            (direction.norm() - 1).abs()
            <= (1e-6 if axis.dtype == torch.float32 else 1e-10)
        )
    )
    if not valid:
        raise ValueError(
            "Expected nonzero markers, opposite pairs, bounded d and a unit axis"
        )

    unit = x / lengths
    q = unit[:, 4]
    z = weights @ unit[:, :4]
    center = weights.abs() @ unit[:, :4]
    power = _dot(z, z)
    raw = _dot(q[:, None] - center, z) / power.clamp_min(1e-12)
    part = torch.where(power > 1e-12, raw, 0.0).squeeze(-1).clamp(-1, 1)
    u = ((d.double()[:, None] - part)[..., None] * z).mean(dim=1)

    # Orthogonalize the second axis first so it cannot restore a query component.
    u = u - _dot(u, q) * q
    transverse = direction - _dot(direction, q) * q
    energy = _dot(transverse, transverse)
    coefficient = _dot(u, transverse) / energy.clamp_min(1e-12)
    u = u - torch.where(energy > 1e-12, coefficient, 0.0) * transverse
    step = u * (0.1 / u.norm(dim=-1, keepdim=True).clamp_min(0.1)) * polarity
    edited = (x[:, 4] + lengths[:, 4] * step).float()
    if not torch.isfinite(edited).all():
        raise ValueError("Query update exceeds FP32 range")
    return edited, part
