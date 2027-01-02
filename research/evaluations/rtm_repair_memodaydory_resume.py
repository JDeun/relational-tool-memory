"""Exact GDP state after retracting or replacing one earlier experience."""

import math

import torch
from rtm_repair_memodaydory_model import unit
from rtm_repair_memodaydory_retro import _check

METHODS = ("dense", "sparse", "transport")


def sample(seed, dtype, length, bench=False):
    """Fixed CPU fixtures with an unseen three-token continuation."""
    b, d = (1, 64) if bench else (2, 8)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    t = length + 3

    def normal(*shape):
        return torch.randn(b, t, *shape, dtype=dtype, generator=rng)

    def uniform(*shape):
        return torch.rand(b, t, *shape, dtype=dtype, generator=rng)

    inputs = (
        normal(2, d),
        normal(3, 2, d),
        normal(3, 4, d),
        -0.1 * uniform(4),
        uniform(3, 4),
    )
    new = torch.randn(b, length, 3, 4, d, dtype=dtype, generator=rng)
    return inputs, new


def _token(state, keys, values, gates, save=None):
    """Update a private, already decayed state. Optional per-write innovations."""
    for j in range(keys.shape[1]):
        k = keys[:, j]
        pred = (k.unsqueeze(-2) @ state).squeeze(-2)
        residual = (values[:, j] - pred) * gates[:, j, :, None]
        if save is not None:
            save[:, j].copy_(residual)
        state.addcmul_(k.unsqueeze(-1), residual.unsqueeze(-2))


def _push(key, damp, gate):
    """Map each key from the end of its own token through all later tokens."""
    b, t, m, n, d = key.shape
    out = torch.empty_like(key)
    linear = torch.eye(d, dtype=key.dtype).expand(b, n, d, d).clone()
    for i in reversed(range(t)):
        keys = key[:, i].transpose(1, 2)
        out[:, i] = (keys @ linear.transpose(-1, -2)).transpose(1, 2)
        if i:
            for j in reversed(range(m)):
                k = keys[:, :, j, :, None]
                linear.sub_(
                    ((linear @ k) * gate[:, i, j, :, None, None]) * k.transpose(-1, -2)
                )
            linear.mul_(damp[:, i, :, None, None])
    return out


@torch.no_grad()
def build(inputs, method):
    """Prepare a cache for a single base timeline; exclude three future tokens."""
    if method not in METHODS or not isinstance(inputs, tuple) or len(inputs) != 5:
        raise ValueError("Unknown method or missing inputs")
    q, k, v, log_g, beta = inputs
    # Validate only the observed prefix; future values cannot affect its state.
    if any(
        not isinstance(x, torch.Tensor) or x.ndim < 2 or x.shape[1] < 4 for x in inputs
    ):
        raise ValueError("A nonempty history and three future positions are required")
    prefix = tuple(x[:, :-3] for x in inputs)
    b, t, h, d, _m, n, f = _check(*prefix)
    key = unit(k[:, :t]).repeat_interleave(n // h, dim=-2)
    value = v[:, :t].clone()
    damp = log_g[:, :t].exp()
    gate = beta[:, :t].clone()
    state = q.new_zeros(b, n, d, f)
    transport = method == "transport"
    stride = 1 if method == "dense" else 11
    extra = (
        torch.empty_like(value)
        if transport
        else q.new_empty((t - 1) // stride, b, n, d, f)
    )
    for i in range(t):
        if not transport and i and i % stride == 0:
            extra[i // stride - 1].copy_(state)
        state.mul_(damp[:, i, :, None, None])
        _token(
            state,
            key[:, i],
            value[:, i],
            gate[:, i],
            extra[:, i] if transport else None,
        )
    cache = (state, key, value, damp, gate, extra)
    return (*cache, _push(key, damp, gate)) if transport else cache


def _delta(key, change, gate):
    # At a fixed token, an earlier change also shifts the residuals that follow.
    diffs = []
    for j in range(key.shape[1]):
        x = change[:, j]
        for r, prev in enumerate(diffs):
            x = x - (key[:, j] * key[:, r]).sum(-1, keepdim=True) * prev
        diffs.append(gate[:, j, :, None] * x)
    return torch.stack(diffs, dim=1)


@torch.no_grad()
def edit(cache, index, replacement):
    """Return a new full state. None means distrust every write at index."""
    state, key, value, damp, gate, extra, *transport = cache
    t = key.shape[1]
    if type(index) is not int or not 0 <= index < t:
        raise ValueError("Invalid history position")
    if replacement is not None and (
        not isinstance(replacement, torch.Tensor)
        or replacement.shape != value[:, index].shape
        or replacement.device != state.device
        or replacement.dtype != state.dtype
        or replacement.layout != torch.strided
        or not torch.isfinite(replacement).all()
    ):
        raise ValueError("Invalid replacement")
    if transport:
        difference = (
            -extra[:, index]
            if replacement is None
            else _delta(key[:, index], replacement - value[:, index], gate[:, index])
        )
        carried = transport[0][:, index].permute(0, 2, 3, 1)
        return state + (carried @ difference.transpose(1, 2))

    stride = 1 if len(extra) == t - 1 else 11
    checkpoint = index // stride
    out = extra[checkpoint - 1].clone() if checkpoint else torch.zeros_like(state)
    for i in range(checkpoint * stride, t):
        out.mul_(damp[:, i, :, None, None])
        if i != index or replacement is not None:
            _token(
                out, key[:, i], replacement if i == index else value[:, i], gate[:, i]
            )
    return out


@torch.no_grad()
def continuation(inputs, state):
    """Continue from an edited state without mutating it."""
    q, k, v, log_g, beta = (x[:, -3:] for x in inputs)
    b, _, h, d, _m, n, f = _check(q, k, v, log_g, beta)
    if state.shape != (b, n, d, f) or state.dtype != q.dtype:
        raise ValueError("Invalid continuation state")
    out = state.clone()
    key = unit(k).repeat_interleave(n // h, dim=-2)
    query = unit(q).repeat_interleave(n // h, dim=-2)
    reads = []
    for i in range(3):
        out.mul_(log_g[:, i, :, None, None].exp())
        _token(out, key[:, i], v[:, i], beta[:, i])
        reads.append((out * query[:, i, ..., None]).sum(-2) / math.sqrt(d))
    return torch.stack(reads, dim=1)
