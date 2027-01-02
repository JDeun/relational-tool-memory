"""Full-state reference for a rank-one intervention in a Dory delta-rule layer."""

import math

import torch


def full(q, k, v, log_g, beta, when, u, w):
    """Add u wᵀ after the chosen token's last update and before its read."""
    if q.ndim != 4 or v.ndim != 5:
        raise ValueError("Expected batched queries and per-update values")
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    if (
        min(b, t, h, d, m, n, f) < 1
        or n % h
        or k.shape != (b, t, m, h, d)
        or v.shape[:2] != (b, t)
        or log_g.shape != (b, t, n)
        or beta.shape != (b, t, m, n)
        or u.shape != (b, n, d)
        or w.shape != (b, n, f)
        or not q.is_floating_point()
        or any(
            x.dtype != q.dtype or x.device != q.device
            for x in (k, v, log_g, beta, u, w)
        )
    ):
        raise ValueError("Inconsistent delta-rule shapes, head groups, dtype or device")
    if (
        when.shape != (b,)
        or when.dtype != torch.long
        or when.device != q.device
        or (when < 0).any()
        or (when >= t).any()
    ):
        raise ValueError("Expected one valid token index per example")

    group = torch.arange(n, device=q.device) // (n // h)

    def heads(x):
        normalized = x / (x.square().sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        return normalized.index_select(-2, group)

    queries, keys = heads(q), heads(k)
    eye = torch.eye(d, dtype=q.dtype, device=q.device)
    state = q.new_zeros((b, n, d, f))
    insertion = u.unsqueeze(-1) @ w.unsqueeze(-2)
    outputs = []
    for token in range(t):
        state = log_g[:, token, :, None, None].exp() * state
        for update in range(m):
            # Explicit affine map (I - beta k kᵀ) S + beta k vᵀ.
            column = keys[:, token, update].unsqueeze(-1)
            gain = beta[:, token, update, :, None, None] * column
            transition = eye - gain @ column.transpose(-2, -1)
            offset = gain @ v[:, token, update].unsqueeze(-2)
            state = transition @ state + offset
        write = (when == token)[:, None, None, None]
        state = torch.where(write, state + insertion, state)
        read = queries[:, token].unsqueeze(-2) @ state
        outputs.append(read.squeeze(-2) / math.sqrt(d))
    return torch.stack(outputs, dim=1)
