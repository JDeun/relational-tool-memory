"""Learn which triples of verified reports matter and how to combine them."""

from itertools import combinations, permutations

import torch
from torch import nn


def candidates(source, context, sign, query, raw):
    """Encode all ordered triples, preserving only ID equality and observed signs.

    For (query, i, j, k), the low six key bits compare source IDs in
    combinations order, the next six compare context IDs in the same order.
    Bin bits 0 through 3 indicate positive i, j, k and current reports.
    """
    if (
        source.ndim != 2
        or source.shape[1] not in (6, 9)
        or context.shape != source.shape
        or sign.shape != source.shape
        or query.shape != (len(source), 2)
        or raw.shape != (len(source),)
    ):
        raise ValueError("Expected six or nine records, a query and one current report")
    if any(t.dtype != torch.long for t in (source, context, query)) or any(
        t.device != source.device for t in (context, sign, query, raw)
    ):
        raise ValueError("IDs must be long and all inputs must share a device")
    if any(not t.is_floating_point() or not (t.abs() == 1).all() for t in (sign, raw)):
        raise ValueError("Historical and current signs must be floating +1 or -1")

    batch, size = source.shape
    order = torch.tensor(
        list(permutations(range(size), 3)), dtype=torch.long, device=source.device
    )
    # Append the query at index E and reuse the equality matrix for all triples.
    sources = torch.cat((source, query[:, :1]), dim=1)
    contexts = torch.cat((context, query[:, 1:]), dim=1)
    equal = (sources[:, :, None] == sources[:, None, :]).long()
    equal.add_(contexts[:, :, None] == contexts[:, None, :], alpha=64)
    indices = (size, *order.unbind(1))
    keys = source.new_zeros((batch, len(order)))
    for bit, (a, b) in enumerate(combinations(range(4), 2)):
        keys.add_(equal[:, indices[a], indices[b]], alpha=1 << bit)

    positive = (sign > 0).long()
    bins = source.new_zeros(keys.shape)
    for bit, column in enumerate(order.unbind(1)):
        bins.add_(positive[:, column], alpha=1 << bit)
    bins.add_((raw > 0)[:, None], alpha=8)
    return keys, bins


class TripletMemory(nn.Module):
    """Softly select records by structure, with a learned value for each sign bin."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(12))
        self.values = nn.Parameter(torch.zeros(16))
        codes = torch.arange(4096)[:, None]
        bits = (codes >> torch.arange(12)) & 1
        self.register_buffer("bits", bits.to(self.weight), persistent=False)

    def forward(self, keys, bins):
        """Return the weighted value [B] and attention [B, number of triples]."""
        if (
            keys.ndim != 2
            or not keys.shape[1]
            or bins.shape != keys.shape
            or keys.dtype != torch.long
            or bins.dtype != torch.long
            or keys.device != self.weight.device
            or bins.device != keys.device
            or not ((keys >= 0) & (keys < 4096) & (bins >= 0) & (bins < 16)).all()
        ):
            raise ValueError("Expected matching long matrices of valid keys and bins")
        scores = self.bits @ self.weight
        attention = scores[keys].softmax(dim=1)
        return (attention * self.values.tanh()[bins]).sum(dim=1), attention
