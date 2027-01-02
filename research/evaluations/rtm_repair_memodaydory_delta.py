"""Propagate an additive, rank-one Dory gated delta-product state edit.

This operates inside a single layer. Keys, gates and queries in that layer
must be taken from the unedited input of the layer. Later layers must run
on its updated output. No second model invocation or label is required.
"""

import math

import torch
from rtm_repair_memodaydory_model import unit


def _compatible(q, *xs):
    if q.dtype not in (torch.float32, torch.float64) or any(
        x.device != q.device or x.dtype != q.dtype or not torch.isfinite(x).all()
        for x in (q, *xs)
    ):
        raise ValueError("Expected finite, colocated FP32 or FP64 tensors")


def correction(q, k, log_g, beta, when, u, w, *, neighbor=None):
    """GDP output delta for insertion after a given token's last update.

    Each row can select a different insertion token. Only a vector per
    value head needs to be propagated. The value vector w never changes.
    """
    if q.ndim != 4 or k.ndim != 5 or beta.ndim != 4 or w.ndim != 3:
        raise ValueError("Expected batched GDP projections and value heads")
    b, t, h, d = q.shape
    m, n = k.shape[2], beta.shape[-1]
    if (
        min(b, t, h, d, m, n, w.shape[-1]) < 1
        or n % h
        or k.shape != (b, t, m, h, d)
        or log_g.shape != (b, t, n)
        or beta.shape != (b, t, m, n)
        or u.shape != (b, n, d)
        or w.shape[:2] != (b, n)
        or when.shape != (b,)
        or when.dtype != torch.long
        or when.device != q.device
        or (when < 0).any()
        or (when >= t).any()
    ):
        raise ValueError("Incompatible grouped heads, shapes or edit index")
    _compatible(q, k, log_g, beta, u, w)
    if (beta < 0).any() or (beta > 1).any() or (log_g > 0).any():
        raise ValueError("Expected nonexpansive gates")
    key = unit(k).repeat_interleave(n // h, dim=-2)
    query = unit(q).repeat_interleave(n // h, dim=-2)
    if neighbor is not None:
        if neighbor.shape != u.shape:
            raise ValueError("Expected one protected key per value head")
        _compatible(q, neighbor)
        axis = neighbor / neighbor.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    state = torch.zeros_like(u)
    response = []
    for i in range(t):
        state = state * log_g[:, i, :, None].exp()
        for j in range(m):
            a = key[:, i, j]
            state = (
                state - a * (a * state).sum(-1, keepdim=True) * beta[:, i, j, :, None]
            )
            if neighbor is not None:
                # Project just the transported change, never the base state.
                state = state - axis * (state * axis).sum(-1, keepdim=True)
        state = torch.where((when == i)[:, None, None], u, state)
        response.append((state * query[:, i]).sum(-1))
    return torch.stack(response, 1)[..., None] * w[:, None] / math.sqrt(d)


def address(target, neighbor, protect):
    """Project off a stable neighbor before normalizing; skip undefined edits."""
    if target.ndim < 1 or target.shape != neighbor.shape or not target.shape[-1]:
        raise ValueError("Expected pairs of key directions")
    _compatible(target, neighbor)
    tiny = 1e-6
    length = neighbor.norm(dim=-1, keepdim=True)
    axis = neighbor / length.clamp_min(tiny)
    vector = target
    if protect:
        vector = target - axis * (target * axis).sum(-1, keepdim=True)
    norm = vector.norm(dim=-1, keepdim=True)
    threshold = tiny * target.norm(dim=-1, keepdim=True).clamp_min(1)
    valid = norm > threshold
    if protect:
        valid = valid & (length > tiny)
    return torch.where(valid, vector / norm.clamp_min(tiny), torch.zeros_like(vector))
