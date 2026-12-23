"""Score-only layer-17 routes with fresh FP32 computation on every call."""

import numpy as np
import torch
from rtm_repair_memodaygroupcost_layer import _pack

ARMS = (
    "product",
    "direct",
    "post",
    "hz",
    "softX",
    "softZ",
    "softHz",
    "meanProduct",
    "concat",
    "postConcat",
    "sparse",
)
IDS = (0, 3, 4, 5, 6, 7, 8, 9, 12, 13, 0)


def _head(heads, key, width, device):
    """Fold the frozen standardization into separate selected and mean weights."""
    loc, sd, w, bias = (
        np.asarray(heads[key + "_" + part], dtype=np.float64)
        for part in ("loc", "sd", "w", "bias")
    )
    size = 2 * width if key in ("concat", "postConcat") else width
    if (
        any(a.shape != (2, size) for a in (loc, sd, w))
        or bias.shape != (2,)
        or (sd <= 0).any()
    ):
        raise ValueError(f"Invalid {key} head")
    w = w / sd
    bias = bias - (loc * w).sum(-1)
    return tuple(
        torch.as_tensor(a, device=device, dtype=torch.float32)
        for a in (w[:, None, :width], bias[:, None], w[:, None, width:])
    )


def prepare(block, raw, heads, index, gemma):
    """Cache only unique inputs, report topology and coefficients.

    Call under inference_mode with prevalidated signs (+1 or -1) and levels
    (4 through 8). The two institutions can assign distinct weights to a pair.
    """
    mlp = block.mlp
    device = next(mlp.parameters()).device
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    post = block.post_feedforward_layernorm if gemma else torch.nn.Identity()
    inputs = torch.as_tensor(raw["x"] if isinstance(raw, dict) else raw, device=device)
    x, endpoints = _pack(inputs, torch.as_tensor(index))
    width = x.shape[-1]
    coeff = {
        key: _head(heads, key, width, device)
        for key in ("direct", "post", "shared", "concat", "postConcat")
    }
    left, right = endpoints
    # Each address covers two questions, each in two languages with four edges.
    rows = endpoints.repeat(1, 2, 1).view(2, 32, 16)

    def read(state, key="shared"):
        w, b, _ = coeff[key]
        return ((state.view(-1, 2, 4, width) * w).sum(-1) + b).flatten()

    def select(scores, sign):
        take = torch.where(sign.view(2, 16, 1) < 0, right, left)
        return scores.index_select(0, take.flatten()).view(2, 16, 16)

    def mixed(gate, up, weight, pair, mean_product):
        a, b = pair.flatten(1)
        p = weight.view(-1, 1, 1)
        q = 1 - p

        def blend(values):
            # Each gather owns its storage. Leave the common source unchanged.
            first = values.index_select(0, a).view(-1, 16, values.shape[-1])
            second = values.index_select(0, b).view_as(first)
            return first.mul_(p).add_(second.mul_(q)).flatten(0, 1)

        if mean_product:
            value = blend(gate * up)
        else:
            value = blend(gate).mul_(blend(up))
        return read(blend(x) + post(mlp.down_proj(value)))

    def run(arm, sign, level):
        if any(
            a.device != device or a.dtype != torch.int8 or a.shape != (32,)
            for a in (sign, level)
        ):
            raise ValueError("Expected 32 int8 signs and levels on the model device")
        if not 0 <= arm < len(ARMS):
            raise ValueError("Unknown route")
        name = ARMS[arm]
        if name in ("product", "meanProduct", "sparse"):
            h = norm(x)
            gate = mlp.act_fn(mlp.gate_proj(h))
            up = mlp.up_proj(h)
            weight = torch.where(sign < 0, 8 - level, level).float() * 0.125
            if name == "sparse":
                # Recompute the 256 ordinary states. Only uncertain addresses
                # need a second projection. Include compaction in the timing.
                base = x + post(mlp.down_proj(gate * up))
                output = select(read(base), sign).view(32, 16)
                ids = torch.nonzero(level < 8, as_tuple=True)[0]
                if ids.numel():
                    extra = mixed(
                        gate,
                        up,
                        weight.index_select(0, ids),
                        rows.index_select(1, ids),
                        False,
                    )
                    output.index_copy_(0, ids, extra.view(-1, 16))
                return output.view(2, 16, 16)
            return mixed(gate, up, weight, rows, name == "meanProduct").view(2, 16, 16)

        state = x if name in ("direct", "softX", "concat") else x + post(mlp(norm(x)))
        if name in ("concat", "postConcat"):
            # The mean part of a linear readout is the mean of its two scores.
            mean_w = coeff[name][2]
            half = (state.view(-1, 2, 4, width) * mean_w).sum(-1).flatten()
            mean = half.index_select(0, endpoints.flatten()).view(2, 16, 16).mean(0)
            return select(read(state, name), sign) + mean
        if name in ("direct", "post", "hz"):
            return select(read(state, "shared" if name == "hz" else name), sign)
        key = {"softX": "direct", "softZ": "post", "softHz": "shared"}[name]
        scores = read(state, key).index_select(0, endpoints.flatten()).view(2, 16, 16)
        p = torch.where(sign < 0, 8 - level, level).view(2, 16, 1).float() * 0.125
        return p * scores[0] + (1 - p) * scores[1]

    return run
