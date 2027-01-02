"""A sparse Dory 6→8 bridge, with exact RMS normalization and a native oracle."""

import math

import rtm_repair_memodaydory_duet_native as duet
import torch
from torch.nn import functional as F

_PREFIX = "model.layers.8."
_UP = _PREFIX + "mixer.up_proj"
_DOWN = _PREFIX + "mixer.down_proj"
# Drop these three tensors after prepare() for a folded-only runtime.
REFERENCE = ("residual", "down", "up")


def _eighth(net):
    c = net.c
    eps = c.get("rms_norm_eps")
    if (
        c["n_input_layers"] <= 8
        or len(c["layer_types"]) <= 8
        or c["layer_types"][8] != "mlp"
        or type(eps) not in (float, int)
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("Expected pre-recurrent Dory MLP 8 with positive RMS epsilon")
    h = c["hidden_size"]
    gamma = duet._check(net.w.get(_PREFIX + "norm.weight"), (h,), "norm 8")
    up = net.w.get(_UP + ".weight")
    if not isinstance(up, torch.Tensor) or up.ndim != 2 or len(up) < 32:
        raise ValueError("Expected at least 32 neurons in MLP 8")
    duet._check(up, (len(up), h), "up 8", finite=False)
    bias = net.w.get(_UP + ".bias")
    if bias is not None:
        duet._check(bias, (len(up),), "bias 8", finite=False)
    return gamma, up, bias


@torch.no_grad()
def fit(net, train):
    """Fit both sparse supports and preactivation units on FP32 training rows."""
    first = duet.fit(net, train, 64)
    six = duet.prepare(net, train, first)
    gamma, up, bias = _eighth(net)
    down = duet._check(
        net.w.get(_DOWN + ".weight"), (train.shape[1], len(up)), "down 8"
    )
    y = train + F.linear(six["z"].relu().square(), six["down"], six["bias"])
    z = F.linear(net.norm(y) * gamma, up, bias)
    strength = z.std(0, correction=0) * torch.linalg.vector_norm(down, dim=0)
    duet._check(strength, (len(up),), "row scores 8")
    rows = torch.argsort(strength, descending=True, stable=True)[:32].clone()
    scale = z.index_select(1, rows).square().mean(0).sqrt().clamp_min(1e-4)
    return {
        "rows6": first["rows"],
        "scale6": first["scale"],
        "rows8": rows,
        "scale8": duet._check(scale, (32,), "row RMS 8"),
    }


def _select(bank, layer, k, up, bias):
    rows = duet._check(bank[f"rows{layer}"], (k,), "row IDs", torch.long, finite=False)
    scale = duet._check(bank[f"scale{layer}"], (k,), "row RMS")
    if (rows < 0).any() or (rows >= len(up)).any() or rows.unique().numel() != k:
        raise ValueError("Expected distinct in-range row identifiers")
    if (scale < 1e-4).any():
        raise ValueError("Invalid scale floor")
    b = up.new_zeros(k) if bias is None else bias.index_select(0, rows)
    return up.index_select(0, rows).double(), b.double(), scale.double()


@torch.no_grad()
def prepare(net, x, bank):
    """Cache RMS and projection terms about the zero-shift residual in FP64."""
    if not isinstance(bank, dict) or bank.keys() != {
        "rows6",
        "scale6",
        "rows8",
        "scale8",
    }:
        raise ValueError("Expected two sets of fitted rows and scales")
    gamma, u, b, d, offset = duet._native(net, x)
    gamma8, u8, b8 = _eighth(net)
    u, b, s = _select(bank, 6, 64, u, b)
    u8, b8, s8 = _select(bank, 8, 32, u8, b8)
    x = x.double()
    z = F.linear(net.norm(x) * gamma.double(), u, b)
    down = d.index_select(1, bank["rows6"]).double()
    up = u8 * gamma8.double()
    residual = x + offset.double()
    a = z.relu().square()
    gram = down.T @ down
    bridge = down.T @ up.T
    cross = residual @ down
    ag = a @ gram
    sq = residual.square().sum(1, keepdim=True) + (a * (2 * cross + ag)).sum(
        1, keepdim=True
    )
    cache = {
        "z": z,
        "scale": s,
        "scale8_sq": s8.square(),
        "bias8": b8,
        "gram": gram,
        "bridge": bridge,
        "cross": cross + ag,
        "square": sq,
        "projected": residual @ up.T + a @ bridge,
        "width": x.new_tensor(x.shape[1]),
        "eps": x.new_tensor(net.c["rms_norm_eps"]),
        "residual": residual,
        "down": down,
        "up": up,
    }
    for key, value in cache.items():
        duet._check(value, value.shape, key, torch.float64)
    return cache


def _folded(data, index, change):
    # For y = y0 + D change, retain y0 D, y0 A^T and ||y0||² only.
    sq = data["square"][index]
    pre = data["projected"][index]
    inner = 2 * data["cross"][index] + change @ data["gram"]
    shifted = sq + (change * inner).sum(1, keepdim=True)
    if (sq < 0).any() or (shifted < 0).any():
        raise ArithmeticError("Unstable residual norm")

    def read(projected, square):
        inv = torch.rsqrt(square / data["width"] + data["eps"])
        return (projected * inv + data["bias8"]).relu().square()

    return read(pre + change @ data["bridge"], shifted) - read(pre, sq)


def _explicit(data, index, active, plain):
    residual = data["residual"][index]

    def read(a):
        state = residual + a @ data["down"].T
        normalized = state * torch.rsqrt(
            state.square().mean(1, keepdim=True) + data["eps"]
        )
        return F.linear(normalized, data["up"], data["bias8"]).relu().square()

    return read(active) - read(plain)


def effect(data, index, delta, *, folded=True):
    """Return differentiable changes in 32 MLP 8 activations, in RMS² units."""
    if (
        type(folded) is not bool
        or not isinstance(index, torch.Tensor)
        or index.ndim != 1
        or not len(index)
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("Expected a nonempty batch and FP64 arithmetic")
    duet._check(index, (len(index),), "indices", torch.long, finite=False)
    duet._check(delta, (len(index), 64), "shift", torch.float64)
    if (index < 0).any() or (index >= len(data["z"])).any():
        raise ValueError("Out of range index")
    z = data["z"][index]
    active = (z + delta * data["scale"]).relu().square()
    plain = z.relu().square()
    if folded:
        diff = _folded(data, index, active - plain)
    else:
        diff = _explicit(data, index, active, plain)
    return duet._check(
        diff / data["scale8_sq"], (len(index), 32), "effect", torch.float64
    )
