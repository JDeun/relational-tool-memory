"""Representations for the final RTM write, before any choice is scored."""

import torch
from rtm_repair_equivariant_run import extended
from rtm_repair_routing_run import route

# In this order each pair shares a representation, with sharp and mild focus.
ARMS = ("separate", "separateSoft", "product", "productSoft", "sum", "sumSoft")
PRIMARY = 5


def focus(features, z, soft):
    result = route(features, z)
    if soft:
        result[..., 5] = torch.tanh(0.5 * result[..., 4])
    return result


def product(features, parts, base, mask):
    # A single write direction per feature, after the original interactions.
    x = extended(features, parts, base, mask)
    return torch.cat(
        [x[..., :6] + x[..., 6:12], x[..., 12:14].sum(-1, keepdim=True), x[..., 14:]],
        -1,
    )


def pooled(features, parts, base, mask):
    # Pool sources separately. The two source contributions retain opposite roles.
    a, b = parts.sum(-1).unbind(-1)
    interactions = features.mean(-2) * ((a + b) / 2)[..., None]
    if mask:
        interactions = torch.where((a * b < 0)[..., None], 0.0, interactions)
    diff, margin = torch.broadcast_tensors((a - b) / 2, base)
    return torch.cat([interactions, torch.stack([diff, margin], -1)], -1).float()


def encoder(i):
    if i < 0 or i >= len(ARMS):
        raise ValueError("Unknown encoding")
    return (extended, product, pooled)[i // 2]
