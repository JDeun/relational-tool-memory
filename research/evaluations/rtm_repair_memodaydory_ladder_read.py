"""Scalar controls for the unconditioned Dory layer-13 endpoint."""

import torch
import torch.nn.functional as F

PATH = "model.layers.13."
UP = PATH + "mixer.up_proj"
DOWN = PATH + "mixer.down_proj"


@torch.no_grad()
def read(net, x, delta, w):
    """Evaluate w·h13(x+delta) without forming h13, and its tangent about x.

    A positive unit-normalization divisor does not affect the classifier sign.
    Folding the down projection changes FP32 reduction and residual rounding.
    The tangent differentiates the real-valued map in FP64, not its rounding.
    """
    if (
        net.c["n_input_layers"] <= 13
        or net.c["layer_types"][13] != "mlp"
        or torch.is_autocast_enabled("cpu")
        or not isinstance(x, torch.Tensor)
        or x.ndim != 2
    ):
        raise ValueError("Expected unconditioned Dory MLP 13 and a matrix of states")
    d = net.c["hidden_size"]
    for tensor, shape, dtype in (
        (x, (len(x), d), torch.float32),
        (delta, x.shape, torch.float32),
        (w, (d,), torch.float64),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.dtype != dtype
            or tensor.shape != shape
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError("Invalid state, displacement or readout")
    gamma = net.w[PATH + "norm.weight"]
    if gamma.dtype != torch.float32 or gamma.device.type != "cpu":
        raise ValueError("Expected CPU FP32 Dory parameters")
    right = net.w[DOWN + ".weight"].double().T @ w
    bias = net.w.get(DOWN + ".bias")
    offset = 0.0 if bias is None else bias.double() @ w

    z = x + delta
    active = net.linear(UP, net.norm(z) * gamma).relu_().square_()
    folded = z.double() @ w + active.double() @ right + offset

    # dr = -r^3 mean(x * delta), where r is the inverse RMS including epsilon.
    base, step = x.double(), delta.double()
    r = torch.rsqrt(base.square().mean(-1, keepdim=True) + net.c["rms_norm_eps"])
    dr = -r.pow(3) * (base * step).mean(-1, keepdim=True)
    up = net.w[UP + ".weight"].double()
    bias = net.w.get(UP + ".bias")
    a = F.linear(base * r * gamma, up, None if bias is None else bias.double()).relu_()
    da = F.linear((step * r + base * dr) * gamma, up)
    tangent = (base + step) @ w + (a.square() + 2 * a * da) @ right + offset
    if not torch.isfinite(folded).all() or not torch.isfinite(tangent).all():
        raise ValueError("Nonfinite layer-13 scalar")
    return {"folded": folded, "tangent": tangent}
