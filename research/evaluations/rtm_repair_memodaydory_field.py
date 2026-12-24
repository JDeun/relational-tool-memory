"""A last-query attention edit conserving each matched field's original mass."""

from math import sqrt

import torch


def transport(q, k, v, spans, last, alpha):
    """Spans [batch,field,source,endpoint] include both endpoints.

    Alpha names the selected source's final share within a field. Return the
    pre-projection change and the original mass per head, field and source.
    """
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.shape != k.shape
        or spans.ndim != 4
        or alpha.ndim != 2
        or q.dtype not in (torch.float32, torch.float64)
        or any(x.device != q.device for x in (k, v, spans, last, alpha))
        or any(x.dtype != q.dtype for x in (k, v, alpha))
        or spans.dtype != torch.long
        or last.dtype != torch.long
    ):
        raise ValueError("Inconsistent tensor dimensions, devices or dtypes")
    b, h, t, d = q.shape
    g = k.size(1)
    fields = spans.size(1)
    if (
        min(b, h, t, d, g, fields) <= 0
        or h % g
        or k.shape != (b, g, t, d)
        or spans.shape != (b, fields, 2, 2)
        or alpha.shape != (b, fields)
        or last.shape != (b,)
        or not all(torch.isfinite(x).all() for x in (q, k, v, alpha))
        or (alpha < 0).any()
        or (alpha > 1).any()
    ):
        raise ValueError("Invalid inputs or field shares")
    left, right = spans.reshape(b, 2 * fields, 2).unbind(-1)
    positions = torch.arange(t, device=q.device)
    mask = (positions >= left[..., None]) & (positions <= right[..., None])
    if (
        (left < 0).any()
        or (left > right).any()
        or (right >= last[:, None]).any()
        or (last >= t).any()
        or (mask.sum(dim=1) > 1).any()
    ):
        raise ValueError("Need disjoint, nonempty fields before each final token")
    query = q[torch.arange(b, device=q.device), :, last].reshape(b, g, h // g, d)
    scores = (query @ k.transpose(-1, -2)) / sqrt(d)
    scores = scores.masked_fill(positions > last[:, None, None, None], -torch.inf)
    weights = scores.softmax(-1)
    # All grouped heads share the same field boundaries. A field may receive
    # zero mass after rounding, so normalize its original logits independently.
    mask = mask[:, None, None, :, :]
    local = scores.unsqueeze(-2).masked_fill(~mask, -torch.inf).softmax(-1)
    mass = (weights.unsqueeze(-2) * mask).sum(-1).reshape(b, h, fields, 2)
    means = (local @ v[:, :, None]).reshape(b, h, fields, 2, d)
    moved = alpha[:, None, :] * mass.sum(-1) - mass[..., 0]
    change = (moved[..., None] * (means[..., 0, :] - means[..., 1, :])).sum(2)
    if not torch.isfinite(change).all() or not torch.isfinite(mass).all():
        raise ValueError("Nonfinite attention edit")
    return change, mass
