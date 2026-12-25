"""Class-specific row selection and preactivation changes at Dory MLP 6."""

import torch
import torch.nn.functional as F

_BASE = "model.layers.6."
_UP = _BASE + "mixer.up_proj"
_DOWN = _BASE + "mixer.down_proj"


def _check(tensor, shape, name, dtype=torch.float32, *, finite=True):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.dtype != dtype
        or tensor.device.type != "cpu"
        or tensor.shape != shape
        or (finite and dtype == torch.float32 and not torch.isfinite(tensor).all())
    ):
        raise ValueError(f"Invalid {name}, expected CPU {dtype} {shape}")
    return tensor


def _weights(net):
    c = net.c
    width = c.get("hidden_size")
    prefix = c.get("n_input_layers")
    kinds = c.get("layer_types")
    up = net.w.get(_UP + ".weight")
    if (
        type(width) is not int
        or width <= 0
        or type(prefix) is not int
        or prefix <= 6
        or not isinstance(kinds, (list, tuple))
        or len(kinds) <= 6
        or kinds[6] != "mlp"
        or c.get("hidden_act") != "relu2"
        or not isinstance(up, torch.Tensor)
        or up.ndim != 2
        or not up.shape[0]
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("Expected native FP32 MLP 6 before recurrence")
    inner = up.shape[0]
    gamma = _check(net.w.get(_BASE + "norm.weight"), (width,), "norm")
    # An inference call must not read weights for discarded rows.
    _check(up, (inner, width), "up", finite=False)
    down = _check(net.w.get(_DOWN + ".weight"), (width, inner), "down", finite=False)
    b_up = net.w.get(_UP + ".bias")
    b_down = net.w.get(_DOWN + ".bias")
    if b_up is not None:
        _check(b_up, (inner,), "up bias", finite=False)
    if b_down is not None:
        _check(b_down, (width,), "down bias")
    return gamma, up, b_up, down, b_down


@torch.no_grad()
def fit(net, train, labels, k=256):
    """Fit stable, changed and pooled row sets from the other seven tools."""
    gamma, up, b_up, down, _ = _weights(net)
    inner, width = up.shape
    if type(k) is not int or not 1 <= k <= inner:
        raise ValueError("Invalid row budget")
    _check(train, (7, 6, 2, 2, width), "training states")
    _check(labels, (7, 6, 2), "labels", torch.bool)
    raw = F.linear(net.norm(train.reshape(-1, width)) * gamma, up, b_up)
    raw = raw.reshape(7, 6, 2, 2, inner)
    active = raw.relu().square()
    # Preserve each tool and language as distinct centering groups.
    raw = raw - raw.mean((1, 3), keepdim=True)
    active = active - active.mean((1, 3), keepdim=True)
    _check(raw, raw.shape, "centered preactivations")
    _check(active, active.shape, "centered activations")
    success = labels[:, :, None, :].expand(-1, -1, 2, -1)
    changed = (labels[:, :, 0] != labels[:, :, 1])[:, :, None, None]
    scale = torch.linalg.vector_norm(down, dim=0)
    rows, template = [], []
    for group in (~changed, changed, torch.ones_like(changed)):
        pos = group & success
        neg = group & ~success
        if pos.any() and neg.any():
            shift = (raw[pos].mean(0) - raw[neg].mean(0)) / 2
            gap = (active[pos].mean(0) - active[neg].mean(0)) / 2
        else:
            shift = gap = scale.new_zeros(inner)
        score = _check(gap.abs() * scale, (inner,), "row score")
        rows.append(torch.argsort(score, descending=True, stable=True)[:k])
        template.append(_check(shift, (inner,), "template"))
    return {"indices": torch.stack(rows), "template": torch.stack(template[:2])}


def _bank(bank, inner):
    if not isinstance(bank, dict) or bank.keys() != {"indices", "template"}:
        raise ValueError("Expected a fitted row bank")
    rows = bank["indices"]
    if (
        not isinstance(rows, torch.Tensor)
        or rows.ndim != 2
        or not 1 <= rows.shape[1] <= inner
    ):
        raise ValueError("Expected nonempty row groups")
    _check(rows, (3, rows.shape[1]), "row IDs", torch.long)
    if (
        (rows < 0).any()
        or (rows >= inner).any()
        or (rows.sort(dim=1).values.diff(dim=1) == 0).any()
    ):
        raise ValueError("Row IDs must be distinct within a group and in range")
    return rows, _check(bank["template"], (2, inner), "templates")


@torch.no_grad()
def apply(net, states, bank, choice, signal, *, tangent=False):
    """Execute only the chosen rows, retaining the unmodified preactivation."""
    gamma, up, b_up, down, b_down = _weights(net)
    inner, width = up.shape
    if (
        type(tangent) is not bool
        or not isinstance(states, torch.Tensor)
        or states.ndim != 3
        or not len(states)
    ):
        raise ValueError("Expected a Boolean flag and nonempty three-slot states")
    n = len(states)
    _check(states, (n, 3, width), "states")
    _check(choice, (n,), "row group", torch.long)
    _check(signal, (n, 3, 2), "signal")
    if (choice < 0).any() or (choice >= 3).any():
        raise ValueError("Unknown row group")
    rows, template = _bank(bank, inner)
    pre = states.new_empty(n, 3, rows.shape[1])
    delta = torch.empty_like(pre)
    h6 = torch.empty_like(states)
    for i, selected in enumerate(rows):
        idx = (choice == i).nonzero().flatten()
        if not idx.numel():
            continue
        x = states.index_select(0, idx).reshape(-1, width)
        b = None if b_up is None else b_up.index_select(0, selected)
        z = F.linear(net.norm(x) * gamma, up.index_select(0, selected), b)
        change = signal.index_select(0, idx).reshape(-1, 2) @ template.index_select(
            1, selected
        )
        if tangent:
            positive = z.relu()
            post = positive.square() + 2 * positive * change
        else:
            post = (z + change).relu().square()
        _check(post, z.shape, "selected activations")
        updated = x + F.linear(post, down.index_select(1, selected), b_down)
        pre[idx] = z.reshape(len(idx), 3, -1)
        delta[idx] = change.reshape(len(idx), 3, -1)
        h6[idx] = updated.reshape(len(idx), 3, width)
    return {
        "h6": _check(h6, states.shape, "h6"),
        "pre": _check(pre, pre.shape, "selected preactivation"),
        "delta": _check(delta, pre.shape, "selected change"),
    }
