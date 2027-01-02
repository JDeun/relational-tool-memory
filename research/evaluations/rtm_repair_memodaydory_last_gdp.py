"""Final-token replay of an unmodified Dory linear-attention mixer."""

import math

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, unit


def _layout(net, x, path):
    if (
        not isinstance(net, Dory)
        or type(net).linear is not Dory.linear
        or type(net).norm is not Dory.norm
        or not isinstance(path, str)
        or path + "conv1d.weight" not in net.w
    ):
        raise ValueError("Expected a bare Dory linear-attention mixer")
    kernel = net.w[path + "conv1d.weight"][:, 0]
    if (
        not isinstance(x, torch.Tensor)
        or x.layout != torch.strided
        or x.device.type != "cpu"
        or x.dtype not in (torch.float32, torch.float64)
        or x.dtype != kernel.dtype
        or x.device != kernel.device
        or x.ndim != 3
        or not x.numel()
        or x.size(2) != net.w[path + "k_proj.weight"].size(1)
    ):
        raise ValueError("Expected matching CPU mixer inputs [batch, time, hidden]")
    c = net.c
    m = c["linear_num_householder"]
    n, f = c["linear_num_value_heads"], c["linear_value_head_dim"]
    h, d = c["linear_num_key_heads"], c["linear_key_head_dim"]
    sizes = m * n * f, m * h * d, h * d
    if kernel.size(0) != sum(sizes) or not kernel.size(1) or n % h:
        raise ValueError("Invalid packed convolution or head layout")
    return m, n, f, h, d, sizes, kernel


def _controls(net, x, path, m, n):
    rate = net.w[path + "A_log"].exp()
    a = net.linear(path + "a_proj", x) + net.w[path + "dt_bias"]
    decay = (-rate * F.softplus(a)).exp()
    beta = net.linear(path + "b_proj", x).sigmoid().unflatten(-1, (m, n))
    return decay, beta


def _advance(state, keys, values, decay, beta):
    # Decay once per token, then apply the Householders in their original order.
    state = state * decay[..., None, None]
    for j in range(keys.size(1)):
        key = keys[:, j, ..., None]
        predicted = (state * key).sum(-2)
        step = beta[:, j, :, None] * (values[:, j] - predicted)
        state = state + key * step.unsqueeze(-2)
    return state


@torch.no_grad()
def cache(net, x, path, last):
    """Save the pre-endpoint GDP state and packed causal convolution history.

    x is the conditioned mixer input. last contains zero-based endpoint indices.
    The returned tensors own their storage and exclude the endpoints and padding.
    Rebuild both whenever prefix inputs, mixer weights or row order change.
    """
    m, n, f, h, d, sizes, kernel = _layout(net, x, path)
    b, t, _ = x.shape
    if (
        not isinstance(last, torch.Tensor)
        or last.device.type != "cpu"
        or last.layout != torch.strided
        or last.dtype != torch.long
        or last.shape != (b,)
        or (last < 0).any()
        or (last >= t).any()
    ):
        raise ValueError("Expected one valid CPU int64 endpoint index per row")
    width = kernel.size(1)
    state = x.new_zeros((b, n, d, f))
    stop = int(last.max())
    if not stop:
        return state, x.new_zeros((b, width - 1, sum(sizes)))

    valid = torch.arange(stop, device="cpu") < last[:, None]
    prefix = x[:, :stop].masked_fill(~valid[..., None], 0)
    # Earlier queries do not enter the GDP state. Project only those needed
    # by the endpoint's causal convolution, including any projection bias.
    vk = torch.cat([net.linear(path + tag + "_proj", prefix) for tag in "vk"], -1)
    padded = F.pad(vk, (0, 0, width - 1, 0))
    if width == 1:
        history = x.new_empty((b, 0, sum(sizes)))
    else:
        rows = torch.arange(b, device="cpu")[:, None]
        idx = last[:, None] + torch.arange(width - 1, device="cpu")
        qidx = idx - (width - 1)
        q = net.linear(path + "q_proj", prefix[rows, qidx.clamp_min(0)])
        q.masked_fill_((qidx < 0)[..., None], 0)
        history = torch.cat((padded[rows, idx], q), dim=-1)

    convolved = (padded.unfold(1, width, 1) * kernel[: vk.size(-1)]).sum(-1)
    v, k = F.silu(convolved).split(sizes[:2], dim=-1)
    values = v.reshape(b, stop, m, n, f)
    keys = unit(k.reshape(b, stop, m, h, d)).repeat_interleave(n // h, dim=-2)
    decay, beta = _controls(net, prefix, path, m, n)
    # Make every step past a row's prefix an identity update.
    decay.masked_fill_(~valid[..., None], 1)
    beta.masked_fill_(~valid[..., None, None], 0)
    for i in range(stop):
        state = _advance(state, keys[:, i], values[:, i], decay[:, i], beta[:, i])
    return state, history


@torch.no_grad()
def replay(net, endpoint, path, saved):
    """Return the mixer output [B, 1, H] for replacement conditioned endpoints."""
    m, n, f, h, d, sizes, kernel = _layout(net, endpoint, path)
    b = len(endpoint)
    if endpoint.size(1) != 1 or not isinstance(saved, tuple) or len(saved) != 2:
        raise ValueError("Expected one replacement per row and a cache tuple")
    shapes = (b, n, d, f), (b, kernel.size(1) - 1, sum(sizes))
    for tensor, shape in zip(saved, shapes, strict=True):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.device != endpoint.device
            or tensor.dtype != endpoint.dtype
            or tensor.shape != shape
        ):
            raise ValueError("Incompatible GDP cache")
    state, history = saved
    packed = torch.cat(
        [net.linear(path + tag + "_proj", endpoint) for tag in "vkq"], -1
    )
    window = torch.cat((history, packed), dim=1)
    convolved = (window.transpose(1, 2) * kernel).sum(-1)
    v, k, q = F.silu(convolved).split(sizes, dim=-1)
    keys = unit(k.reshape(b, m, h, d)).repeat_interleave(n // h, dim=-2)
    query = unit(q.reshape(b, h, d)).repeat_interleave(n // h, dim=-2)
    decay, beta = _controls(net, endpoint, path, m, n)
    state = _advance(state, keys, v.reshape(b, m, n, f), decay[:, 0], beta[:, 0])
    out = (state * query[..., None]).sum(-2) / math.sqrt(d)
    gated = out.reshape(b, 1, n * f) * F.silu(net.linear(path + "z_proj", endpoint))
    grouped = net.norm(gated.reshape(b, 1, h, -1)).reshape(b, 1, n * f)
    return net.linear(path + "out_proj", grouped * net.w[path + "norm.weight"])
