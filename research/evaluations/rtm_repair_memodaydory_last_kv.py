"""Prefix-only KV state for one changed Dory full-attention endpoint."""

import torch
import torch.nn.functional as F


def _tensor(x, shape, dtype):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "cpu"
        and x.layout == torch.strided
        and x.shape == shape
        and x.dtype == dtype
    )


def _layout(net, x, path, last):
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 3
        or not x.numel()
        or x.device.type != "cpu"
        or x.layout != torch.strided
        or x.dtype not in (torch.float32, torch.float64)
        or not isinstance(path, str)
        or not callable(getattr(net, "linear", None))
    ):
        raise ValueError("Expected a nonempty CPU mixer input and projection path")
    b, _, hidden = x.shape
    if not _tensor(last, (b,), torch.long) or (last < 0).any():
        raise ValueError("Expected one nonnegative CPU endpoint per row")
    try:
        heads, kv, d = (
            net.c[key]
            for key in ("num_attention_heads", "num_key_value_heads", "head_dim")
        )
        weights = net.w
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Missing full-attention configuration") from exc
    if any(type(k) is not int or k <= 0 for k in (heads, kv, d)) or heads % kv:
        raise ValueError("Invalid query or KV head counts")
    for tag, shape in (
        ("q", (heads * d, hidden)),
        ("k", (kv * d, hidden)),
        ("v", (kv * d, hidden)),
        ("o", (hidden, heads * d)),
    ):
        name = path + tag + "_proj"
        if not _tensor(weights.get(name + ".weight"), shape, x.dtype):
            raise ValueError(f"Invalid projection {name}")
        bias = weights.get(name + ".bias")
        if bias is not None and not _tensor(bias, (shape[0],), x.dtype):
            raise ValueError(f"Invalid bias {name}")
    return heads, kv, d


@torch.no_grad()
def cache(net, x, path, last):
    """Return (K, V, last) with K,V shaped [B, KV heads, max(last), head dim].

    Only the valid tokens preceding each endpoint enter the projections.
    The stored prefix owns its storage and does not retain the input graph.
    """
    _, kv, d = _layout(net, x, path, last)
    width = int(last.max())
    if width >= x.shape[1]:
        raise ValueError("Endpoint outside the input sequence")
    valid = torch.arange(width, device=last.device)[None, :] < last[:, None]
    prefix = x[:, :width][valid]
    if not torch.isfinite(prefix).all():
        raise ValueError("Nonfinite prefix")

    def project(tag):
        saved = x.new_zeros((len(x), kv, width, d))
        if width:
            rows = net.linear(path + tag + "_proj", prefix)
            if not torch.isfinite(rows).all():
                raise ValueError("Nonfinite prefix projection")
            saved.transpose(1, 2)[valid] = rows.reshape(-1, kv, d)
        return saved

    return project("k"), project("v"), last.clone()


@torch.no_grad()
def replay(net, endpoint, path, saved):
    """Project a replacement final token against its own prefix and itself."""
    if not isinstance(saved, tuple) or len(saved) != 3:
        raise ValueError("Expected cached K, V and endpoint indices")
    key, value, last = saved
    heads, kv, d = _layout(net, endpoint, path, last)
    if endpoint.shape[1] != 1 or not torch.isfinite(endpoint).all():
        raise ValueError("Expected one finite endpoint per row")
    b, width = len(endpoint), int(last.max())
    shape = (b, kv, width, d)
    if any(not _tensor(t, shape, endpoint.dtype) for t in (key, value)):
        raise ValueError("Incorrect prefix shape or dtype")
    positions = torch.arange(width + 1, device=last.device)
    visible = positions[None, :] <= last[:, None]
    invalid = positions[None, :-1] >= last[:, None]
    for t in (key, value):
        if not torch.isfinite(t).all() or t.transpose(1, 2)[invalid].any():
            raise ValueError("Invalid prefix values or padding")
    rows = torch.arange(b, device=last.device)

    def append(prefix, tag):
        # Pad into fresh storage. Some endpoints replace a padding slot.
        out = F.pad(prefix, (0, 0, 0, 1))
        out[rows, :, last, :] = net.linear(path + tag + "_proj", endpoint).reshape(
            b, kv, d
        )
        return out

    # Heads that share a KV head occupy the query axis. Each such query
    # sees the same causal prefix, without duplicating the KV tensors.
    query = net.linear(path + "q_proj", endpoint).reshape(b, kv, heads // kv, d)
    mixed = F.scaled_dot_product_attention(
        query,
        append(key, "k"),
        append(value, "v"),
        attn_mask=visible[:, None, None, :],
    )
    result = net.linear(path + "o_proj", mixed.reshape(b, 1, heads * d))
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite attention output")
    return result
