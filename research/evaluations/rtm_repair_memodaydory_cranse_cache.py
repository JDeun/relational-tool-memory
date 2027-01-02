"""CRANSE: keep only the layer-zero state and the taps needed by a replacement."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import unit

_LAYER = "model.layers.0."
_MIX = _LAYER + "mixer."


class Cache(NamedTuple):
    tail: torch.Tensor
    state: torch.Tensor


def _project(net, x):
    u = net.norm(x) * net.w[_LAYER + "norm.weight"]
    packed = torch.cat([net.linear(_MIX + tag + "_proj", u) for tag in "vkq"], -1)
    decay = -net.w[_MIX + "A_log"].exp() * F.softplus(
        net.linear(_MIX + "a_proj", u) + net.w[_MIX + "dt_bias"]
    )
    beta = torch.sigmoid(net.linear(_MIX + "b_proj", u))
    return u, packed, decay, beta


def _parts(net, windows):
    c = net.c
    m = c["linear_num_householder"]
    h, d = c["linear_num_key_heads"], c["linear_key_head_dim"]
    n, f = c["linear_num_value_heads"], c["linear_value_head_dim"]
    convolved = (windows * net.w[_MIX + "conv1d.weight"][:, 0]).sum(-1)
    v, k, q = F.silu(convolved).split((m * n * f, m * h * d, h * d), dim=-1)
    key = unit(k.unflatten(-1, (m, h, d))).repeat_interleave(n // h, dim=-2)
    return v.unflatten(-1, (m, n, f)), key, q.unflatten(-1, (h, d))


@torch.no_grad()
def prepare(net, prefix):
    """Solve the prefix innovations once and reduce them to the terminal state."""
    taps = net.w[_MIX + "conv1d.weight"].shape[-1] - 1
    if prefix.ndim != 3 or not 1 <= taps <= prefix.shape[1]:
        raise ValueError("Need at least one complete convolution history")
    _, packed, decay, beta = _project(net, prefix)
    windows = F.pad(packed, (0, 0, taps, 0)).unfold(1, taps + 1, 1)
    v, key, _ = _parts(net, windows)
    b, t, m, n, _ = v.shape
    k = key.flatten(1, 2).transpose(1, 2)
    values = v.flatten(1, 2).transpose(1, 2)
    scale = beta.reshape(b, t * m, n, 1).transpose(1, 2)
    clock = decay.transpose(1, 2).cumsum(-1).repeat_interleave(m, dim=-1)
    dist = (clock.unsqueeze(-1) - clock.unsqueeze(-2)).clamp_max(0).exp()
    lower = torch.tril((k @ k.transpose(-1, -2)) * dist * scale, diagonal=-1)
    steps = torch.linalg.solve_triangular(
        lower, scale * values, upper=False, unitriangular=True
    )
    # Each update contributes its outer product, decayed to the last prefix token.
    state = k.transpose(-1, -2) @ (dist[:, :, -1, :, None] * steps)
    return Cache(packed[:, -taps:].clone(), state)


@torch.no_grad()
def finish(net, cache, slots):
    """Read one replacement slot per row, leaving the original cache reusable."""
    if slots.ndim != 2 or slots.shape[0] != cache.state.shape[0]:
        raise ValueError("Expected one slot per cached row")
    u, packed, decay, beta = _project(net, slots)
    windows = torch.cat((cache.tail, packed[:, None]), dim=1).transpose(1, 2)
    v, key, q = _parts(net, windows)
    b, m, n, f = v.shape
    h, d = q.shape[-2:]
    state = cache.state * decay.exp()[..., None, None]
    gates = beta.reshape(b, m, n, 1)
    for j in range(m):
        k = key[:, j, :, :, None]
        delta = gates[:, j] * (v[:, j] - (state * k).sum(-2))
        state.add_(k * delta.unsqueeze(-2))
    query = unit(q).repeat_interleave(n // h, dim=-2)
    read = (state * query[..., None]).sum(-2) / math.sqrt(d)
    gated = read.reshape(b, n * f) * F.silu(net.linear(_MIX + "z_proj", u))
    groups = net.norm(gated.reshape(b, h, -1)).reshape(b, n * f)
    return slots + net.linear(_MIX + "out_proj", groups * net.w[_MIX + "norm.weight"])
