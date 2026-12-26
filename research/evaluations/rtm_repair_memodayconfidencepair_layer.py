"""Confidence-weighted gate and value interventions at the answer token."""

from contextlib import contextmanager

import torch


def _weight(p, n, device):
    if p.dtype != torch.float32 or p.shape != (n,) or p.device != device:
        raise ValueError("Expected one FP32 confidence per pair on the input device")
    if not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Endpoint weights must be probabilities")
    return p[:, None]


def _blend(pair, weight):
    return weight * pair[0] + (1 - weight) * pair[1]


def mix(block, x, p, gemma):
    """Return product of means, mean of products, and covariance reconstruction."""
    if x.ndim != 3 or x.shape[0] != 2 or x.dtype != torch.float32:
        raise ValueError("Expected two FP32 endpoint states per pair")
    weight = _weight(p, x.shape[1], x.device)
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    mlp = block.mlp
    normalized = norm(x)
    gate = mlp.act_fn(mlp.gate_proj(normalized))
    up = mlp.up_proj(normalized)
    skip = _blend(x, weight)
    product = _blend(gate, weight) * _blend(up, weight)
    direct = _blend(gate * up, weight)
    covariance = weight * (1 - weight) * (gate[0] - gate[1]) * (up[0] - up[1])

    def finish(value):
        delta = mlp.down_proj(value)
        if gemma:
            delta = block.post_feedforward_layernorm(delta)
        return skip + delta

    return finish(product), finish(direct), finish(direct - covariance)


@contextmanager
def intervene(block, end, lookup, targets, p, gemma):
    """Apply one paired intervention in a full batch, restoring hooks on exit."""
    metadata = (end, lookup, targets, p)
    if all(value is None for value in metadata):
        yield
        return
    if any(value is None for value in metadata):
        raise ValueError("Partial intervention metadata")
    for index, shape in ((end, (16,)), (lookup, (2, 16)), (targets, (16,))):
        if (
            index.shape != shape
            or index.dtype != torch.long
            or index.device != end.device
        ):
            raise ValueError("Malformed answer positions or report indices")
    rows = torch.arange(16, device=end.device)
    if (
        not torch.equal(targets.sort().values, rows)
        or (end < 0).any()
        or ((lookup < 0) | (lookup >= 16)).any()
    ):
        raise ValueError("Expected valid endpoints and one target per report")
    weight = _weight(p, 16, end.device)
    cols = end[targets]
    positions = lookup, end[lookup]
    mlp = block.mlp
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    output = block.post_feedforward_layernorm if gemma else mlp
    activation = isinstance(mlp.act_fn, torch.nn.Module)
    gate_source = mlp.act_fn if activation else mlp.gate_proj
    state = {}

    def remember(module, args):
        if state:
            raise ValueError("Repeated feed-forward intervention")
        x = args[0]
        state["offset"] = _blend(x[positions], weight) - x[targets, cols]

    def gate(module, args, out):
        # An activation module may be reused outside the target block.
        if "offset" not in state:
            return
        # A functional activation has no hooks. Apply it to the captured logits.
        values = out[positions]
        state["gate"] = _blend(values if activation else mlp.act_fn(values), weight)

    def up(module, args, out):
        state["up"] = _blend(out[positions], weight)

    def replace(module, args):
        value = args[0].clone()
        value[targets, cols] = state.pop("gate") * state.pop("up")
        return (value, *args[1:])

    def residual(module, args, out):
        # Gemma normalizes the down projection before adding the residual.
        result = out.clone()
        result[targets, cols] += state.pop("offset")
        state["complete"] = True
        return result

    with (
        norm.register_forward_pre_hook(remember),
        gate_source.register_forward_hook(gate),
        mlp.up_proj.register_forward_hook(up),
        mlp.down_proj.register_forward_pre_hook(replace),
        output.register_forward_hook(residual),
    ):
        yield
    if state.keys() != {"complete"}:
        raise ValueError("Incomplete feed-forward intervention")
