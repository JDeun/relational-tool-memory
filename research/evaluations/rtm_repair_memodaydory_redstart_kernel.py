"""REDSTART layer-zero key group. No output projection or full token-stream pass.

The one-head path gathers its own four-dimensional rows before any projection.
Repeated token IDs within this call share input projections, never convolutions.
Leading branch indices 0 and 1 mean source A and B, irrespective of word order.
"""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import unit

ROOT = "model.layers.0."
P = ROOT + "mixer."
TOL = 1e-8


class Inputs(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    decay: torch.Tensor
    beta: torch.Tensor
    gate: torch.Tensor
    weight: torch.Tensor


def channels(cfg, group, small):
    """Select update-major projection rows, with original uncompressed strides."""
    h = cfg["linear_num_key_heads"]
    nt = cfg["linear_num_value_heads"]
    dt = cfg["linear_key_head_dim"]
    ft = cfg["linear_value_head_dim"]
    m = cfg["linear_num_householder"]
    if nt % h or not 0 <= group < h:
        raise ValueError("Invalid key group")
    d, f, n = (min(dt, 4), min(ft, 4), 1) if small else (dt, ft, nt // h)
    heads = group * (nt // h) + torch.arange(n)
    q = group * dt + torch.arange(d)
    z = (heads[:, None] * ft + torch.arange(f)).flatten()
    j = torch.arange(m)[:, None]
    v = (j * nt * ft + z).flatten()
    k = (j * h * dt + q).flatten()
    b = (j * nt + heads).flatten()
    conv = torch.cat((v, m * nt * ft + k, m * (nt * ft + h * dt) + q))
    return {"q": q, "k": k, "v": v, "a": heads, "b": b, "z": z, "conv": conv}


def project(net, ids, group, small):
    ix = channels(net.c, group, small)
    b, t = ids.shape
    m = net.c["linear_num_householder"]
    n = len(ix["a"])
    d = len(ix["q"])
    f = len(ix["z"]) // n
    unique, inverse = torch.unique(ids, return_inverse=True)
    u = (
        net.norm(net.w["model.embed_tokens.weight"][unique])
        * net.w[ROOT + "norm.weight"]
    )

    def rows(name, key):
        return net.w[P + name].index_select(0, ix[key])

    def table(tag):
        name = tag + "_proj."
        bias = rows(name + "bias", tag) if P + name + "bias" in net.w else None
        return F.linear(u, rows(name + "weight", tag), bias).double()

    # A, beta and the output gate depend only on ID as well.
    decay = (
        -rows("A_log", "a").double().exp()
        * F.softplus(table("a") + rows("dt_bias", "a").double())
    ).exp()
    beta = table("b").sigmoid().reshape(-1, m, n)
    gate = F.silu(table("z"))
    packed = torch.cat([table(tag) for tag in "vkq"], -1)[inverse]
    kernel = rows("conv1d.weight", "conv")[:, 0].double()
    width = kernel.size(1)
    windows = F.pad(packed, (0, 0, width - 1, 0)).unfold(1, width, 1)
    v, k, q = F.silu((windows * kernel).sum(-1)).split((m * n * f, m * d, d), -1)
    return Inputs(
        unit(q),
        k.reshape(b, t, m, d),
        v.reshape(b, t, m, n, f),
        decay[inverse],
        beta[inverse],
        gate[inverse],
        rows("norm.weight", "z").double(),
    )


def roles(masks):
    if (
        masks.dtype != torch.bool
        or masks.size(1) != 3
        or masks[:, :, 0].any()
        or (masks.sum(1) > 1).any()
        or not masks.any(2).all()
    ):
        raise ValueError(
            "Expected nonempty disjoint A, B, ending spans after the prefix"
        )
    a, b, end = masks.unbind(1)
    sign = (a | end).long() - b.long()
    return torch.stack((sign, -sign), 1)


def change(x, i, prev, role, controls=False):
    """One causal selection per physical branch and per control.

    Dimensions of prev are batch, source, mode, value head, coordinate.
    Mode 3 computes the counterfactual instantaneous effect off the clean state.
    """
    first = prev[..., 0, :]
    index = first.abs().argmax(-1, keepdim=True)
    polarity = torch.where(first.gather(-1, index) < 0, -1, 1)
    if controls:
        index[:, :, 1] = 0
        polarity[:, :, 1] = 1
    sign = role[:, :, None, None] * polarity
    raw = x.k[:, None, None, i, -1]
    scale = sign.to(raw.dtype) * 0.5
    dk = scale * x.k[:, None, None, i - 1, -1]
    if controls:
        dk[:, :, 2] = 0
    key = unit(raw + dk)
    value = x.v[:, None, None, i, -1]
    diff = x.v[:, None, None, i - 1, -1] - value
    selected = (index == torch.arange(first.size(-1))).unsqueeze(-2)
    updated = value + scale[..., None] * selected * diff
    changed = (key != unit(raw)).any(-1) | (updated != value).any((-2, -1))
    # Outside the three fields no coordinate is used, despite causal drift.
    return (
        key,
        updated,
        torch.cat((index.masked_fill(sign == 0, -1), sign), -1),
        changed,
    )


def matrix(x, role, controls=False):
    """Propagate live writes. In the controls pack, the fourth state stays clean."""
    b, t, m, n, f = x.v.shape
    d = x.q.size(-1)
    modes = 4 if controls else 1
    state = x.q.new_zeros((b, 2, modes, n, d, f))

    reads, choices, changed, instant = [], [], [], []
    plain = unit(x.k)

    def read(vector):
        if controls:
            return (state * vector[..., None, :, None]).sum(-2)
        # For the uncompressed group, avoid materializing a matrix-sized
        # product for each innovation and each query.
        return (vector[..., None, None, :] @ state).squeeze(-2)

    for i in range(t):
        state *= x.decay[:, None, None, i, :, None, None]
        query = x.q[:, None, None, i]
        for j in range(m):
            key = plain[:, None, None, i, j]
            val = x.v[:, None, None, i, j]
            beta = x.beta[:, None, None, i, j, :, None]
            if i and j == m - 1:
                key, val, pick, delta = change(x, i, reads[-1], role[:, :, i], controls)
                choices.append(pick)
                changed.append(delta)
                if controls:
                    # Hold the clean pre-update state fixed. Compute only the
                    # current key/value innovation's contribution to this read.
                    clean = state[:, :, 3]
                    k = key[:, :, 3]
                    step = beta[:, :, 0] * (
                        val[:, :, 3] - (clean * k[:, :, None, :, None]).sum(-2)
                    )
                    base = (clean * query[:, :, 0, None, :, None]).sum(-2)
                    instant.append(
                        (base + step * (k * query[:, :, 0]).sum(-1)[..., None, None])
                        / math.sqrt(d)
                    )
                    key[:, :, 3] = plain[:, None, i, j]
                    val[:, :, 3] = x.v[:, None, i, j]
            column = key[..., None, :, None]
            step = beta * (val - read(key))
            state.addcmul_(column, step.unsqueeze(-2))
        prev = read(query) / math.sqrt(d)
        reads.append(prev)
        if controls and i == 0:
            instant.append(prev[:, :, 3])
    out = torch.stack(reads, 3)
    if controls:
        out = torch.cat((out, torch.stack(instant, 2).unsqueeze(2)), 2)
    return out, torch.stack(choices, 3), torch.stack(changed, 3)


def expansion(x, role):
    """Independent causal inner products with decayed innovations, no matrix."""
    b, t, m, n, f = x.v.shape
    keys = x.q.new_empty((b, 2, 1, m * t, x.q.size(-1)))
    steps = x.q.new_empty((b, 2, 1, m * t, n, f))
    reads, choices, changed = [], [], []
    plain = unit(x.k)

    def dot(r, count):
        coeff = (keys[:, :, :, :count] * r.unsqueeze(-2)).sum(-1)
        return (coeff[..., None, None] * steps[:, :, :, :count]).sum(3)

    for i in range(t):
        steps[:, :, :, : i * m] *= x.decay[:, None, None, None, i, :, None]
        for j in range(m):
            u = i * m + j
            key = plain[:, None, None, i, j]
            val = x.v[:, None, None, i, j]
            if i and j == m - 1:
                key, val, pick, delta = change(x, i, reads[-1], role[:, :, i])
                choices.append(pick)
                changed.append(delta)
            keys[:, :, :, u] = key
            steps[:, :, :, u] = x.beta[:, None, None, i, j, :, None] * (
                val - dot(key, u)
            )
        reads.append(dot(x.q[:, None, None, i], (i + 1) * m) / math.sqrt(x.q.size(-1)))
    return torch.stack(reads, 3), torch.stack(choices, 3), torch.stack(changed, 3)


def features(net, x, reads, masks):
    gated = reads.flatten(-2) * x.gate[:, None, None]
    z = net.norm(gated) * x.weight
    weights = masks.to(z.dtype) / masks.sum(-1, keepdim=True)
    pooled = weights[:, None, None] @ z
    return z, pooled


@torch.inference_mode()
def paths(net, ids, masks, group):
    if ids.shape != (masks.size(0), masks.size(2)):
        raise ValueError("Token and field dimensions differ")
    role = roles(masks)
    small = project(net, ids, group, True)
    native, choices, changed = matrix(small, role, True)
    direct, picks, deltas = expansion(small, role)
    full = project(net, ids, group, False)
    larger, _, writes = matrix(full, role)
    z, pool = features(net, small, native, masks)
    folded, fpool = features(net, small, direct, masks)
    _, gpool = features(net, full, larger, masks)
    values = dict(
        zip(
            ("small", "fixed", "value", "removed", "output"),
            pool.unbind(2),
            strict=True,
        )
    )
    values["fold"] = fpool[:, :, 0]
    values["group"] = gpool[:, :, 0]
    active = role[:, :, None, 1:] != 0
    flags = {
        "foldFeatures": all(
            torch.allclose(a[:, :, 0], b[:, :, 0], rtol=0, atol=TOL)
            for a, b in ((native, direct), (z, folded), (pool, fpool))
        ),
        "foldChoices": torch.equal(choices[:, :, 0], picks[:, :, 0]),
        "commonIntact": all(
            not (difference & ~active).any() for difference in (changed, deltas, writes)
        )
        and torch.equal(values["removed"][:, 0], values["removed"][:, 1]),
        "actualWrite": bool(changed[:, :, 0].any() and writes.any()),
    }
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise ArithmeticError("Nonfinite field mean")
    return values, flags
