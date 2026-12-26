"""SWIVEL direct control for a fresh, single marker at layers 3 and 4."""

import torch
import torch.nn.functional as F


def _unit(x):
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)


def endpoint(net, x):
    """Read the marker via scalar key products without a key-by-value state."""
    if x.ndim != 3 or x.shape[1:] != (1, 8):
        raise ValueError("Expected a single WAKE marker per row")
    if x.dtype != torch.float64 or x.device.type != "cpu":
        raise ValueError("Expected CPU float64 markers")
    c, w = net.c, net.w
    mlp = "model.layers.3."
    a = net.norm(x) * w[mlp + "norm.weight"]
    up = net.linear(mlp + "mixer.up_proj", a)
    y = x + net.linear(mlp + "mixer.down_proj", F.relu(up).square())

    layer = "model.layers.4."
    path = layer + "mixer."
    u = net.norm(y) * w[layer + "norm.weight"]
    b = len(x)
    m = c["linear_num_householder"]
    h, d = c["linear_num_key_heads"], c["linear_key_head_dim"]
    n, f = c["linear_num_value_heads"], c["linear_value_head_dim"]

    # Left padding is zero, so only the last depthwise tap survives.
    packed = torch.cat([net.linear(path + tag + "_proj", u) for tag in "vkq"], -1)
    v, k, q = F.silu(packed * w[path + "conv1d.weight"][:, 0, -1]).split(
        (m * n * f, m * h * d, h * d), -1
    )
    values = v.reshape(b, m, h, n // h, f)
    keys = _unit(k.reshape(b, m, h, d))
    query = _unit(q.reshape(b, h, d))
    beta = torch.sigmoid(net.linear(path + "b_proj", u)).reshape(b, m, h, n // h, 1)

    def dot(left, right):
        return (left * right).sum(dim=-1)[..., None, None]

    # Decay multiplies the zero initial state. Value heads sharing a key
    # head share its scalar overlaps but keep separate innovations.
    innovations = []
    read = torch.zeros_like(values[:, 0])
    for i in range(m):
        key = keys[:, i]
        residual = values[:, i]
        for j, step in enumerate(innovations):
            residual = residual - dot(key, keys[:, j]) * step
        step = beta[:, i] * residual
        innovations.append(step)
        read = read + dot(query, key) * step

    gated = (read.reshape(b, 1, n * f) / d**0.5) * F.silu(
        net.linear(path + "z_proj", u)
    )
    grouped = net.norm(gated.reshape(b, 1, h, n // h * f)).reshape(b, 1, n * f)
    return y + net.linear(path + "out_proj", grouped * w[path + "norm.weight"])
