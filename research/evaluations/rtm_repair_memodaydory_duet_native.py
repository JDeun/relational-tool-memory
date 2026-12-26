"""A fixed sparse subset of Dory MLP 6 with a learned preactivation write."""

import torch
from torch.nn import functional as F

_LAYER = "model.layers.6."
_UP = _LAYER + "mixer.up_proj"
_DOWN = _LAYER + "mixer.down_proj"


def _check(tensor, shape, name, dtype=torch.float32, *, finite=True):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.device.type != "cpu"
        or tensor.dtype != dtype
        or tensor.shape != shape
    ):
        raise ValueError(f"Invalid {name}, expected CPU {dtype} {shape}")
    # Do not allocate a full state-sized copy for a validity check.
    if finite:
        lo, hi = torch.aminmax(tensor.detach())
        if not (torch.isfinite(lo) and torch.isfinite(hi)):
            raise ValueError(f"Nonfinite {name}")
    return tensor


def _native(net, x):
    c = net.c
    kinds = c.get("layer_types")
    width = c.get("hidden_size")
    up = net.w.get(_UP + ".weight")
    if (
        not isinstance(kinds, (list, tuple))
        or len(kinds) <= 6
        or kinds[6] != "mlp"
        or type(c.get("n_input_layers")) is not int
        or c["n_input_layers"] <= 6
        or c.get("hidden_act") != "relu2"
        or type(width) is not int
        or width < 1
        or not isinstance(up, torch.Tensor)
        or up.ndim != 2
        or not len(up)
        or not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or not len(x)
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError(
            "Expected FP32 pre-recurrent Dory MLP 6 and a matrix of states"
        )
    inner = len(up)
    _check(x, (len(x), width), "layer 5 output")
    gamma = _check(net.w.get(_LAYER + "norm.weight"), (width,), "normalization")
    # Only selected rows and columns may be read during sparse inference.
    _check(up, (inner, width), "up projection", finite=False)
    down = _check(
        net.w.get(_DOWN + ".weight"), (width, inner), "down projection", finite=False
    )
    bias_up = net.w.get(_UP + ".bias")
    if bias_up is not None:
        _check(bias_up, (inner,), "up bias", finite=False)
    bias_down = net.w.get(_DOWN + ".bias")
    if bias_down is None:
        bias_down = x.new_zeros(width)
    return gamma, up, bias_up, down, _check(bias_down, (width,), "down bias")


@torch.no_grad()
def fit(net, train, k=64):
    """Learn row order and native shift units on the training endpoints only."""
    gamma, up, bias, down, _ = _native(net, train)
    if type(k) is not int or not 1 <= k <= len(up):
        raise ValueError("Invalid row budget")
    z = F.linear(net.norm(train) * gamma, up, bias)
    strength = z.std(0, correction=0) * torch.linalg.vector_norm(down, dim=0)
    _check(strength, (len(up),), "row scores")
    rows = torch.argsort(strength, descending=True, stable=True)[:k].clone()
    scale = z.index_select(1, rows).square().mean(0).sqrt().clamp_min(1e-4)
    return {"rows": rows, "scale": _check(scale, (k,), "row RMS")}


@torch.no_grad()
def prepare(net, x, bank):
    """Select the affine map once, without evaluating discarded neurons."""
    gamma, up, bias, down, offset = _native(net, x)
    if not isinstance(bank, dict) or bank.keys() != {"rows", "scale"}:
        raise ValueError("Expected fitted row identifiers and scales")
    rows = bank["rows"]
    if (
        not isinstance(rows, torch.Tensor)
        or rows.ndim != 1
        or not 1 <= len(rows) <= len(up)
    ):
        raise ValueError("Invalid row vector")
    k = len(rows)
    _check(rows, (k,), "row IDs", torch.long, finite=False)
    if (rows < 0).any() or (rows >= len(up)).any() or rows.unique().numel() != k:
        raise ValueError("Expected distinct in-range row identifiers")
    scale = _check(bank["scale"], (k,), "row RMS")
    if (scale < 1e-4).any():
        raise ValueError("Invalid scale floor")
    selected = None if bias is None else bias.index_select(0, rows)
    z = F.linear(net.norm(x) * gamma, up.index_select(0, rows), selected)
    return {
        "x": x,
        "z": _check(z, (len(x), k), "preactivation"),
        "down": _check(down.index_select(1, rows), (x.shape[1], k), "selected columns"),
        "bias": offset,
        "scale": scale,
    }


def _validate(data, delta, w):
    if not isinstance(data, dict) or data.keys() != {"x", "z", "down", "bias", "scale"}:
        raise ValueError("Expected a prepared sparse layer")
    x, z = data["x"], data["z"]
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or min(x.shape) == 0
        or not isinstance(z, torch.Tensor)
        or z.ndim != 2
        or not z.shape[1]
        or x.dtype not in (torch.float32, torch.float64)
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("Expected FP32 or FP64 sparse inputs")
    n, h = x.shape
    k = z.shape[1]
    for key, shape in (
        ("x", (n, h)),
        ("z", (n, k)),
        ("down", (h, k)),
        ("bias", (h,)),
        ("scale", (k,)),
    ):
        _check(data[key], shape, key, x.dtype)
    if not (data["scale"] > 0).all():
        raise ValueError("Nonpositive row scale")
    _check(delta, (n, k), "shift", x.dtype)
    _check(w, (h,), "readout", x.dtype)


def _project(data, delta, w):
    shift = delta * data["scale"]
    active = (data["z"] + shift).relu().square()
    # Project the offset separately to avoid making an N by H residual.
    base = data["x"] @ w + data["bias"] @ w
    columns = data["down"].T @ w
    return shift, active, base, columns


def folded(data, delta, w):
    """Differentiable exact real-valued contraction for a scalar head."""
    _validate(data, delta, w)
    _, active, base, columns = _project(data, delta, w)
    return _check(base + active @ columns, base.shape, "folded score", w.dtype)


def forward(data, delta, w):
    """Native sparse write, contracted score and tangent at zero shift."""
    _validate(data, delta, w)
    shift, active, base, columns = _project(data, delta, w)
    after = data["x"] + F.linear(active, data["down"], data["bias"])
    _check(after, data["x"].shape, "layer 6 output", w.dtype)
    z = data["z"].relu()
    plain = z.square()
    out = {
        "score": after @ w,
        "folded": base + active @ columns,
        "tangent": base + (plain + 2 * z * shift) @ columns,
        "plain": base + plain @ columns,
    }
    for name, value in out.items():
        _check(value, base.shape, name, w.dtype)
    return {"after": after, **out}
