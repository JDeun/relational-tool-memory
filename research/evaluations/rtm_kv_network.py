"""Packed row updates of a Qwen3 block. Rows not requested retain their old KV."""

import numpy as np
import torch
from rtm_qwen3_stream import weight
from torch.nn import functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv


def initial(tensors, ids):
    vocab, back = np.unique(ids, return_inverse=True)
    lookup = weight(tensors["token_embd.weight"], vocab)
    return lookup[back.reshape(ids.shape)]


def step(layer, x, active, mask, rot, base=None):
    b, t, _d = x.shape
    row, pos = active.nonzero(as_tuple=True)
    if row.numel() == 0 or not active.any(1).all():
        raise ValueError("empty edit")
    keep = torch.cumsum(active.long(), 1)[row, pos] - 1
    h = x[row, pos]
    a = layer.self_attn
    z = layer.input_layernorm(h)

    def heads(m):
        return m(z).view(len(row), -1, a.head_dim)

    q = a.q_norm(heads(a.q_proj))
    k = a.k_norm(heads(a.k_proj))
    v = heads(a.v_proj)
    c, s = (e[row, pos] for e in rot)
    q, k = apply_rotary_pos_emb(q, k, c, s, unsqueeze_dim=1)
    if base is None:
        key, val = [k.new_zeros((b, t, *k.shape[1:])) for _ in range(2)]
    else:
        key, val = (u.clone() for u in base)
    key[row, pos] = k
    val[row, pos] = v
    n = int(active.sum(1).max())
    query = q.new_zeros((b, n, *q.shape[1:]))
    query[row, keep] = q
    allow = torch.zeros((b, n, t), dtype=torch.bool)
    allow[row, keep] = mask[row, pos]
    memory = [repeat_kv(u.transpose(1, 2), a.num_key_value_groups) for u in (key, val)]
    att = F.scaled_dot_product_attention(
        query.transpose(1, 2), *memory, attn_mask=allow[:, None], scale=a.scaling
    )
    delta = a.o_proj(att.transpose(1, 2)[row, keep].flatten(1))
    mid = h + delta
    out = mid + layer.mlp(layer.post_attention_layernorm(mid))
    updated = torch.zeros_like(x)
    updated[row, pos] = out
    return updated, (key, val), delta


def bits(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def cycle(old, new, active):
    # old is the immutable rollback snapshot. Redo uses a saved patch.
    old = old.contiguous()
    live = new.clone()
    patch = live[active].clone()
    live[active] = old[active]
    if not bits(live, old):
        raise ValueError("withdrawal mismatch")
    live[active] = patch
    if not bits(live, new):
        raise ValueError("redo mismatch")
    return int(patch.numel() * patch.element_size())


def err(a, b):
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("nonfinite state")
    return float((a - b).abs().max()) / max(1.0, float(a.abs().max()))


def compare(a, b):
    return [err(a[0], b[0]), err(a[1][0], b[1][0]), err(a[1][1], b[1][1])]


def normalize(c, tensors, h):
    return F.rms_norm(
        h, (h.shape[-1],), weight(tensors["output_norm.weight"]), c.rms_norm_eps
    )


def logits(c, tensors, h, digits):
    x = normalize(c, tensors, h)
    return x @ weight(tensors["output.weight"], np.array(digits)).T


def full_compare(c, tensors, h, prefix):
    # Chunk every vocabulary row. Accumulate one global max for each example.
    x = normalize(c, tensors, torch.cat((h, prefix)))
    mx = torch.ones(len(h))
    delta = torch.zeros(len(h))
    largest = torch.full((2 * len(h), 3), -torch.inf)
    token = torch.zeros_like(largest, dtype=torch.long)
    tensor = tensors["output.weight"]
    size = tensor.data.shape[0]
    for start in range(0, size, 2048):
        w = weight(tensor, np.arange(start, min(start + 2048, size)))
        scores = x @ w.T
        left, right = scores.chunk(2)
        mx = torch.maximum(mx, left.abs().amax((1, 2)))
        delta = torch.maximum(delta, (left - right).abs().amax((1, 2)))
        val, i = scores.max(-1)
        token = torch.where(val > largest, start + i, token)
        largest = torch.maximum(largest, val)
    if not (torch.isfinite(mx).all() and torch.isfinite(delta).all()):
        raise ValueError("logits")
    a, b = token.chunk(2)
    return (delta / mx).tolist(), (a != b).sum(1).tolist(), size


def decode(out):
    if out.shape != (3, 2) or not torch.isfinite(out).all():
        raise ValueError("bad logits")
    first = int(out[0].argmax())
    return [first, int(out[first + 1].argmax())]
