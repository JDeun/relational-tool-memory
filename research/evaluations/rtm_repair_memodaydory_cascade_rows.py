"""Narrow the current compact Dory projection map a second time."""

import torch
from rtm_repair_memodaydory_suffix_model import Suffix


@torch.no_grad()
def narrow(net, indices):
    """Keep strictly increasing local rows of the live layer-46 batch.

    The caller narrows its own activations and global row indices, or stops
    immediately for an empty selection. The layer-42 trace stays global.
    """
    if (
        not isinstance(net, Suffix)
        or net._recall_trace is None
        or net._ids is None
        or net._marks is None
        or net.expand is None
        or not net.n_unique
    ):
        raise ValueError("Expected a nonempty prepared suffix batch")
    count = len(net._ids)
    if (
        not isinstance(indices, torch.Tensor)
        or indices.device.type != "cpu"
        or indices.layout != torch.strided
        or indices.dtype != torch.long
        or indices.ndim != 1
        or (indices < 0).any()
        or (indices >= count).any()
        or (indices[1:] <= indices[:-1]).any()
    ):
        raise ValueError("Expected strictly increasing local CPU int64 row indices")
    if len(indices) == count:
        return
    if not len(indices):
        net.n_trimmed = net.n_valid = net.n_unique = 0
        return

    # Identical projection IDs can occur only in an original pair's prefix.
    # If the owner left, its surviving partner now owns those projections.
    previous = net.expand.index_select(0, indices)
    valid = previous != net.n_unique
    owned = valid.clone()
    owned[1:] &= previous[1:] != previous[:-1]
    gather = owned.flatten().nonzero().flatten()
    expanded = owned.flatten().cumsum(0).view_as(previous) - 1
    expanded[1:] = torch.where(owned[1:], expanded[1:], expanded[:-1])
    expanded[~valid] = len(gather)

    net._ids = net._ids.index_select(0, indices)
    net._marks = net._marks.index_select(0, indices)
    net.gather, net.expand = gather, expanded
    net._restore = expanded.flatten().masked_fill(~valid.flatten(), 0)
    net._pad = (~valid.flatten()).nonzero().flatten()
    net._shared = net.prefix = net._snapshot = None
    net.n_trimmed = net._ids.numel()
    net.n_valid = int(valid.sum())
    net.n_unique = len(gather)
