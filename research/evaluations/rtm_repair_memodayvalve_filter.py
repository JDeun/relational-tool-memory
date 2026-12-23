"""Read a remembered source from the native V cache and mask the other report."""

import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_text import _piece, _symbol
from rtm_repair_memodaynotice_text import _options
from torch import nn
from torch.nn import functional as F


def fields(tok, i, question, pair, flag):
    """Same tokenization as notice.suffix; the public field map carries no choice."""
    ids = []
    owner = []
    for b in (int(flag), 1 - int(flag)):
        newline = _piece(tok, "\n")
        ids.extend(newline)
        owner.extend([-1] * len(newline))
        span = [_symbol(tok, "AB"[b])] + _piece(tok, ": " + pair[b])
        ids.extend(span)
        owner.extend([b] * len(span))
    lines = _options(tok, i, ids, question)
    owner.extend([-1] * (len(lines[0]) - len(ids)))
    return lines, owner, _symbol(tok, "-")


def slots(cache, donors):
    """Head-concatenated vectors for A, B and the final prefix position."""
    items = tensors(cache)
    layer = min(k[0] for k in items if k[0] >= 1 and k[1:] == ("values", 0))
    v = items[layer, "values", 0]
    if (
        v.ndim != 4
        or v.shape[-2] != cache.get_seq_length()
        or not all(0 <= p < v.shape[-2] - 1 for p in donors)
        or donors[0] == donors[1]
    ):
        raise ValueError("Missing or ambiguous source positions")
    return layer, torch.stack([v[:, :, p, :].flatten(1) for p in (*donors, -1)], dim=1)


class SourceFilter(nn.Module):
    """Parameter-free read adapter. The source decision is made inside forward."""

    def forward(self, ids, vectors, fields, fill, invert=False):
        if vectors.shape[:2] != (ids.shape[0], 3) or fields.shape != (ids.shape[1],):
            raise ValueError("Mismatched token or cache dimensions")
        v = F.normalize(vectors.float(), dim=-1, eps=1e-12)
        sim = (v[:, :2] * v[:, 2:3]).sum(dim=-1)
        bit = sim[:, 1] > sim[:, 0]
        if invert:
            bit = ~bit
        hidden = (fields[None] >= 0) & (fields[None] != bit[:, None].long())
        return ids.masked_fill(hidden, fill), sim


def filtered_read(tail, cache, layout, donors, rows, device, invert=False):
    from rtm_repair_memodaynotice_run import read

    lines, owner, fill = layout
    span = torch.tensor(owner, device=device)
    adapter = SourceFilter()
    snapshots = []

    def apply(module, args, kwargs):
        _, v = slots(kwargs["past_key_values"], donors)
        ids, sim = adapter(kwargs["input_ids"], v, span, fill, invert)
        snapshots.append(sim)
        return args, {**kwargs, "input_ids": ids}

    with tail.net.register_forward_pre_hook(apply, with_kwargs=True):
        scores, n = read(tail, lines, device, cache, rows)
    if len(snapshots) != 1:
        raise ValueError("Filter must run exactly once on the suffix")
    return scores, n, snapshots[0].reshape(rows, 2, 2)
