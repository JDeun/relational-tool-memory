"""Unconditioned Dory layer 12 over two memory slots and self, then endpoint 13."""

import math

import torch
import torch.nn.functional as F

ATTN = "model.layers.12."
MLP = "model.layers.13."


def _fp32(x, shape, name, *, finite=True):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or x.layout != torch.strided
        or x.dtype != torch.float32
        or x.shape != shape
        or (finite and not torch.isfinite(x).all())
    ):
        raise ValueError(f"Invalid CPU FP32 {name}, expected {shape}")
    return x


def _layout(net):
    c = net.c
    hidden, heads, kv, d, prefix = (
        c.get(key)
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "n_input_layers",
        )
    )
    up = net.w.get(MLP + "mixer.up_proj.weight")
    if not isinstance(up, torch.Tensor) or up.ndim != 2:
        raise ValueError("Expected layer 13 up projection")
    inner = up.shape[0]
    if (
        any(type(n) is not int or n <= 0 for n in (hidden, heads, kv, d, inner, prefix))
        or heads % kv
        or prefix <= 13
        or c.get("hidden_act") != "relu2"
        or not isinstance(c.get("layer_types"), (tuple, list))
        or tuple(c["layer_types"][12:14]) != ("full_attention", "mlp")
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("Expected FP32 Dory attention and MLP before recurrence")
    for base in (ATTN, MLP):
        _fp32(net.w.get(base + "norm.weight"), (hidden,), base + "norm")
    # The frozen checkpoint is validated at load. Check its layout here without
    # scanning entire matrices every time a hypothesis changes.
    for base, tag, size, width in (
        (ATTN, "q", heads * d, hidden),
        (ATTN, "k", kv * d, hidden),
        (ATTN, "v", kv * d, hidden),
        (ATTN, "o", hidden, heads * d),
        (MLP, "up", inner, hidden),
        (MLP, "down", hidden, inner),
    ):
        path = base + "mixer." + tag + "_proj"
        _fp32(net.w.get(path + ".weight"), (size, width), path, finite=False)
        bias = net.w.get(path + ".bias")
        if bias is not None:
            _fp32(bias, (size,), path + ".bias")
    return hidden, heads, kv, d, inner


@torch.no_grad()
def forward(
    net, states, *, fixed=None, freeze_q=False, freeze_k=False, explicit=False, w13=None
):
    """Read the last slot only. The fixed path never replaces values or residuals.

    Returned weights in the SDPA arm are independently reconstructed diagnostics.
    The explicit arm uses grouped head products to evaluate the same attention.
    With w13 it contracts the layer-13 down projection into the readout. The
    FP64 scalar omits the native FP32 down-projection and residual rounding.
    """
    if any(type(flag) is not bool for flag in (freeze_q, freeze_k, explicit)):
        raise ValueError("Expected Boolean switches")
    if fixed is None and (freeze_q or freeze_k):
        raise ValueError("Freezing a projection requires reference states")
    hidden, heads, kv, d, inner = _layout(net)
    if w13 is not None and (
        not explicit
        or not isinstance(w13, torch.Tensor)
        or w13.device.type != "cpu"
        or w13.layout != torch.strided
        or w13.dtype != torch.float64
        or w13.shape != (hidden,)
        or not torch.isfinite(w13).all()
    ):
        raise ValueError("Expected an explicit read with a finite CPU FP64 vector")
    if not isinstance(states, torch.Tensor) or states.ndim != 3 or not len(states):
        raise ValueError("Expected a nonempty matrix of three-slot rows")
    n = len(states)
    _fp32(states, (n, 3, hidden), "states")
    if fixed is not None:
        _fp32(fixed, states.shape, "fixed")
    gamma = net.w[ATTN + "norm.weight"]

    def normalize(x):
        # Compact.linear reserves 3-D projections for packed text prefills.
        u = net.norm(x.reshape(3 * n, hidden)) * gamma
        return _fp32(u, (3 * n, hidden), "attention input")

    actual = normalize(states)
    ref = normalize(fixed) if freeze_q or freeze_k else actual

    def project(tag, x, width):
        value = net.linear(ATTN + "mixer." + tag + "_proj", x)
        return _fp32(value, (len(x), width), tag)

    q = project("q", (ref if freeze_q else actual)[2::3], heads * d).reshape(
        n, heads, d
    )
    k = (
        project("k", ref if freeze_k else actual, kv * d)
        .reshape(n, 3, kv, d)
        .transpose(1, 2)
    )
    v = project("v", actual, kv * d).reshape(n, 3, kv, d).transpose(1, 2)
    reps = heads // kv
    key = k.repeat_interleave(reps, 1)
    value = v.repeat_interleave(reps, 1)
    if explicit:
        logits = q.reshape(n, kv, reps, d) @ k.transpose(-1, -2)
        grouped = (logits / math.sqrt(d)).softmax(-1)
        weights = grouped.reshape(n, heads, 3)
        context = (grouped @ v).reshape(n, heads * d)
    else:
        # The final query sees both memories and self. A causal 1x3 mask
        # would restrict the query to the first memory.
        context = F.scaled_dot_product_attention(
            q.unsqueeze(2), key, value, is_causal=False
        ).reshape(n, heads * d)
        logits = (q.unsqueeze(2) * key).sum(-1)
        weights = (logits / math.sqrt(d)).softmax(-1)
    _fp32(logits.reshape(n, heads, 3), (n, heads, 3), "logits")
    _fp32(weights, (n, heads, 3), "weights")
    _fp32(context, (n, heads * d), "context")
    h12 = _fp32(states[:, -1] + project("o", context, hidden), (n, hidden), "h12")
    u = net.norm(h12) * net.w[MLP + "norm.weight"]
    z = net.linear(MLP + "mixer.up_proj", u)
    _fp32(z, (n, inner), "MLP preactivation")
    active = F.relu(z).square()
    result = {
        "query": q,
        "key": key,
        "value": value,
        "weights": weights,
        "h12": h12,
    }
    if w13 is None:
        down = net.linear(MLP + "mixer.down_proj", active)
        h13 = h12 + _fp32(down, (n, hidden), "MLP output")
        result["h13"] = _fp32(h13, (n, hidden), "h13")
    else:
        right = net.w[MLP + "mixer.down_proj.weight"].double().T @ w13
        folded = h12.double() @ w13 + active.double() @ right
        bias = net.w.get(MLP + "mixer.down_proj.bias")
        if bias is not None:
            folded = folded + bias.double() @ w13
        if not torch.isfinite(folded).all():
            raise ValueError("Nonfinite folded score")
        result["folded"] = folded
    return result
