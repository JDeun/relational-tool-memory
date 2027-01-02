"""Dory layer 5 grouped causal attention with two mutable marker positions.

A write changes only the selected key and value vectors. Responses are head
outputs before the shared output projection. No token is added to the prefix.
"""

import math

import torch
from torch.nn import functional as F

_PREFIX = "model.layers.5."
REFERENCE = ("key", "value")


def _check(tensor, shape, dtype, device, name):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != shape
        or tensor.device != device
        or tensor.dtype != dtype
        or tensor.layout != torch.strided
    ):
        raise ValueError(
            f"Expected {name} of shape {shape} and dtype {dtype} on {device}"
        )


def _projection(net, x, name, heads, selected, d):
    path = _PREFIX + "mixer." + name + "_proj"
    weight = net.w.get(path + ".weight")
    bias = net.w.get(path + ".bias")
    _check(weight, (heads * d, x.shape[-1]), x.dtype, x.device, path)
    rows = (selected[:, None] * d + torch.arange(d, device=x.device)).flatten()
    if bias is not None:
        _check(bias, (heads * d,), x.dtype, x.device, path + " bias")
        bias = bias.index_select(0, rows)
    out = F.linear(x, weight.index_select(0, rows), bias)
    return out.unflatten(-1, (4, d))


def _scores(q, key, queries):
    # Keep each query's own causal cutoff, including its current token.
    dots = (q.transpose(1, 2) @ key.transpose(-2, -1)).transpose(1, 2)
    positions = torch.arange(key.shape[2], device=q.device)
    future = positions > queries[:, :, None, None]
    return (dots / math.sqrt(q.shape[-1])).masked_fill(future, -torch.inf)


def _mean(probs, value):
    return (probs.transpose(1, 2) @ value).transpose(1, 2)


def _positions(slots):
    return slots[:, None, None, :].expand(-1, 3, 4, -1)


def _slot_rows(slots, d):
    return slots[:, None, :, None].expand(-1, 4, -1, d)


@torch.no_grad()
def prepare(net, h, slots, queries):
    """Project the first query head of KV groups floor(i * n_kv / 4)."""
    c = net.c
    nq, nk, d = (
        c.get(k) for k in ("num_attention_heads", "num_key_value_heads", "head_dim")
    )
    if (
        not isinstance(h, torch.Tensor)
        or h.ndim != 3
        or min(h.shape) < 1
        or any(type(i) is not int or i <= 0 for i in (nq, nk, d))
        or nk < 4
        or nq % nk
        or c.get("n_input_layers", 0) <= 5
        or len(c.get("layer_types", ())) <= 5
        or c["layer_types"][5] != "full_attention"
        or torch.is_autocast_enabled(h.device.type)
    ):
        raise ValueError(
            "Expected pre-recurrent full attention with at least four KV groups"
        )
    n, t, width = h.shape
    device = h.device
    _check(h, (n, t, c["hidden_size"]), torch.float32, device, "layer 4 output")
    _check(slots, (n, 2), torch.long, device, "marker positions")
    _check(queries, (n, 3), torch.long, device, "query positions")
    if (
        (slots < 0).any()
        or (slots[:, 0] == slots[:, 1]).any()
        or (queries >= t).any()
        or (queries[:, :, None] <= slots[:, None, :]).any()
    ):
        raise ValueError("Two distinct prefix slots must precede every query")
    gamma = net.w.get(_PREFIX + "norm.weight")
    _check(gamma, (width,), h.dtype, device, "normalization")
    groups = torch.arange(4, device=device) * nk // 4
    x = net.norm(h) * gamma
    selected = x[torch.arange(n, device=device)[:, None], queries]
    q = _projection(net, selected, "q", nq, groups * (nq // nk), d)
    key = _projection(net, x, "k", nk, groups, d).transpose(1, 2)
    value = _projection(net, x, "v", nk, groups, d).transpose(1, 2)
    # Preserve the statistics' precision when users later cast the cache
    # to FP64 to compare the folded and explicit paths and their gradients.
    logits = _scores(q.double(), key.double(), queries)
    logits.scatter_(-1, _positions(slots), -torch.inf)
    pool_lse = torch.logsumexp(logits, -1, keepdim=True)
    pool_mean = _mean(logits.softmax(-1), value.double())
    rows = _slot_rows(slots, d)
    data = {
        "q": q,
        "key": key,
        "value": value,
        "queries": queries.clone(),
        "slots": slots.clone(),
        "marker_key": key.gather(2, rows).transpose(1, 2),
        "marker_value": value.gather(2, rows).transpose(1, 2),
        "pool_lse": pool_lse,
        "pool_mean": pool_mean,
    }
    for name in ("q", "key", "value", "pool_lse", "pool_mean"):
        lo, hi = torch.aminmax(data[name])
        if not (torch.isfinite(lo) and torch.isfinite(hi)):
            raise ValueError(f"Nonfinite {name}")
    return data


def forward(data, index, dk, dv, *, folded=True):
    """Return causal head responses [B,3,4,d] and marker weights [B,3,4,2]."""
    q = data["q"]
    if (
        type(folded) is not bool
        or not isinstance(index, torch.Tensor)
        or index.ndim != 1
        or not len(index)
        or not isinstance(dk, torch.Tensor)
        or dk.dtype not in (torch.float32, torch.float64)
        or torch.is_autocast_enabled(q.device.type)
    ):
        raise ValueError("Expected a nonempty index and FP32 or FP64 marker changes")
    b, d = len(index), q.shape[-1]
    _check(index, (b,), torch.long, q.device, "index")
    _check(dk, (b, 2, 4, d), dk.dtype, q.device, "key change")
    _check(dv, (b, 2, 4, d), dk.dtype, q.device, "value change")
    if (index < 0).any() or (index >= len(q)).any():
        raise ValueError("Invalid index")

    def take(name):
        return data[name].index_select(0, index).to(dk.dtype)

    q = take("q")
    if folded:
        key = take("marker_key") + dk
        value = take("marker_value") + dv
        scores = torch.einsum("bqhd,bshd->bqhs", q, key) / math.sqrt(d)
        probs = torch.cat((scores, take("pool_lse")), dim=-1).softmax(-1)
        marker = probs[..., :2]
        out = torch.einsum("bqhs,bshd->bqhd", marker, value) + probs[..., 2:] * take(
            "pool_mean"
        )
    else:
        slots = data["slots"].index_select(0, index)
        rows = _slot_rows(slots, d)
        key = take("key").scatter_add_(2, rows, dk.transpose(1, 2))
        value = take("value").scatter_add_(2, rows, dv.transpose(1, 2))
        logits = _scores(q, key, data["queries"].index_select(0, index))
        probs = logits.softmax(-1)
        out, marker = _mean(probs, value), probs.gather(-1, _positions(slots))
    return out, marker
