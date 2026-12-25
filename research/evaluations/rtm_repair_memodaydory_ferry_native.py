"""FERRY. Intervene once on Dory layer 7, value head zero under key group zero.

All cache tensors begin with the prompt dimension. q is the unit stop query,
k and v are its three post-SiLU keys (still raw) and values, beta and log_g
are the stop gates. before and after flank its three updates. backward is the
unit end query transported to just after the stop. For the explicit oracle
tail_k (normalized), tail_v, tail_beta, tail_log_g use absolute time indices
in (stops, ends]. end_q is the unit end query. Drop REFERENCE for folded use.
"""

import math

import torch
from torch.nn import functional as F

_LAYER = "model.layers.7."
_MIX = _LAYER + "mixer."
REFERENCE = ("tail_k", "tail_v", "tail_beta", "tail_log_g", "end_q", "stops", "ends")


def _check(x, shape, dtype, name):
    if (
        not isinstance(x, torch.Tensor)
        or x.shape != shape
        or x.dtype != dtype
        or x.device.type != "cpu"
        or x.layout != torch.strided
    ):
        raise ValueError(f"Expected CPU {dtype} {name} with shape {shape}")


def _channels(count, heads, width):
    # Projections pack (update, head, channel), with channel fastest.
    return (
        torch.arange(count)[:, None] * (heads * width) + torch.arange(width)
    ).flatten()


def _project(net, h):
    c = net.c
    m, n, f, g, d = (
        c[k]
        for k in (
            "linear_num_householder",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "linear_key_head_dim",
        )
    )
    if (
        c["n_input_layers"] <= 7
        or c["layer_types"][7] != "linear_attention"
        or m != 3
        or min(n, f, g, d) < 1
        or n % g
    ):
        raise ValueError("Expected Dory pre-loop layer 7 with three updates")
    gamma = net.w[_LAYER + "norm.weight"]
    _check(gamma, (h.shape[2],), torch.float32, "norm")
    u = net.norm(h) * gamma

    def proj(tag, rows, size):
        name = _MIX + tag + "_proj"
        w = net.w[name + ".weight"]
        _check(w, (size, h.shape[-1]), torch.float32, name)
        b = net.w.get(name + ".bias")
        if b is not None:
            _check(b, (size,), torch.float32, name + " bias")
            b = b.index_select(0, rows)
        return F.linear(u, w.index_select(0, rows), b)

    iv, ik, iq = _channels(m, n, f), _channels(m, g, d), torch.arange(d)
    nv, nk, nq = m * n * f, m * g * d, g * d
    packed = torch.cat(
        (proj("v", iv, nv), proj("k", ik, nk), proj("q", iq, nq)), dim=-1
    )
    kernel = net.w[_MIX + "conv1d.weight"]
    _check(kernel, (nv + nk + nq, 1, 4), torch.float32, "causal kernel")
    taps = kernel[:, 0].index_select(0, torch.cat((iv, ik + nv, iq + nv + nk)))
    padded = F.pad(packed, (0, 0, 3, 0))
    mixed = F.silu((padded.unfold(1, 4, 1) * taps).sum(-1))
    v, k, q = mixed.split((m * f, m * d, d), dim=-1)
    rate = net.w[_MIX + "A_log"].reshape(n)[0].exp()
    bias = net.w[_MIX + "dt_bias"].reshape(n)[0]
    log_g = -rate * F.softplus(proj("a", torch.tensor([0]), n).squeeze(-1) + bias)
    beta = proj("b", _channels(m, n, 1), m * n).sigmoid()
    return (
        q.double(),
        k.unflatten(-1, (m, d)).double(),
        v.unflatten(-1, (m, f)).double(),
        log_g.double(),
        beta.double(),
    )


def _unit(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def _step(state, key, value, log_g, beta):
    state = state * log_g.exp()[:, None, None]
    for j in range(3):
        k = key[:, j, :, None]
        residual = value[:, j] - (state * k).sum(-2)
        state = state + k * (beta[:, j, None] * residual)[:, None, :]
    return state


def _read(state, q):
    return (state * q.unsqueeze(-1)).sum(-2) / math.sqrt(q.shape[-1])


def _tail(data, index, state, *, reverse):
    start, end = data["stops"][index], data["ends"][index]
    distance = end - start
    for step in range(int(distance.max())):
        pos = end - step if reverse else start + step + 1
        active = step < distance
        pos = torch.where(active, pos, end)
        k = data["tail_k"][index, pos]
        beta = data["tail_beta"][index, pos]
        log_g = data["tail_log_g"][index, pos]
        if reverse:
            # A difference evolves without the additive values. Apply the
            # symmetric rank-one factors in reverse order to the final query.
            r = state
            for j in (2, 1, 0):
                dot = (r * k[:, j]).sum(-1, keepdim=True)
                r = r - k[:, j] * (beta[:, j, None] * dot)
            state = torch.where(active[:, None], r * log_g.exp()[:, None], state)
        else:
            v = data["tail_v"][index, pos]
            next_state = _step(state, k, v, log_g, beta)
            state = torch.where(active[:, None, None], next_state, state)
    return state


@torch.no_grad()
def prepare(net, h, stops, ends):
    """Project only the selected channels in FP32. Recur in FP64."""
    if (
        not isinstance(h, torch.Tensor)
        or h.ndim != 3
        or min(h.shape) < 1
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("Expected nonempty FP32 states after layer 6")
    b, t, _ = h.shape
    _check(h, (b, t, net.c["hidden_size"]), torch.float32, "layer 6 output")
    _check(stops, (b,), torch.long, "stop indices")
    _check(ends, (b,), torch.long, "end indices")
    if (
        (stops < 0).any()
        or (stops >= t).any()
        or (ends >= t).any()
        or (ends - stops < 4).any()
    ):
        raise ValueError("Each stop needs at least four following tokens")
    q, k, v, log_g, beta = _project(net, h)
    raw = k
    q, k = _unit(q), _unit(k)
    before = k.new_zeros((b, k.shape[-1], v.shape[-1]))
    for i in range(int(stops.max())):
        nxt = _step(before, k[:, i], v[:, i], log_g[:, i], beta[:, i])
        before = torch.where((stops > i)[:, None, None], nxt, before)
    index = torch.arange(b)
    pos = (index, stops)
    after = _step(before, k[pos], v[pos], log_g[pos], beta[pos])
    data = {
        "q": q[pos],
        "k": raw[pos],
        "v": v[pos],
        "log_g": log_g[pos],
        "beta": beta[pos],
        "before": before,
        "after": after,
        "stops": stops.clone(),
        "ends": ends.clone(),
        "tail_k": k,
        "tail_v": v,
        "tail_beta": beta,
        "tail_log_g": log_g,
        "end_q": q[index, ends],
    }
    data["backward"] = _tail(data, index, data["end_q"], reverse=True)
    for name, tensor in data.items():
        if not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite FERRY cache: " + name)
    return data


def forward(data, index, dk, dv, dg, *, folded=True, reset=False, trace=False):
    """Return immediate and end pre-gate response changes, including 1/sqrt(d)."""
    if (
        type(folded) is not bool
        or type(reset) is not bool
        or not isinstance(index, torch.Tensor)
        or index.ndim != 1
        or not len(index)
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("Expected a nonempty index and FP64 arithmetic")
    b = len(index)
    _check(index, (b,), torch.long, "row index")
    _check(dk, (b, data["k"].shape[-1]), torch.float64, "key shift")
    _check(dv, (b, data["v"].shape[-1]), torch.float64, "value shift")
    _check(dg, (b,), torch.float64, "decay shift")
    if (index < 0).any() or (index >= len(data["q"])).any():
        raise ValueError("Out of range prompt index")
    k, v = data["k"][index], data["v"][index]
    k = _unit(torch.cat((k[:, :2], (k[:, 2] + dk)[:, None]), dim=1))
    v = torch.cat((v[:, :2], (v[:, 2] + dv)[:, None]), dim=1)
    log_g = data["log_g"][index] * dg.exp()
    if not torch.isfinite(log_g).all() or (log_g > 0).any():
        raise ValueError("Invalid log decay")
    state = _step(data["before"][index], k, v, log_g, data["beta"][index])
    base = data["after"][index]
    immediate = _read(state - base, data["q"][index])
    if reset:
        state = base
    if folded:
        final = _read(state - base, data["backward"][index])
    else:
        head = data["end_q"][index]
        out = _tail(data, index, state, reverse=False)
        plain = _tail(data, index, base, reverse=False)
        final = _read(out, head) - _read(plain, head)
    if trace:
        if folded:
            raise ValueError("Trace requires explicit states")
        return immediate, final, state, out, base, plain
    return immediate, final
