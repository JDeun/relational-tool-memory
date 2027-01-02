"""Differentiate a scalar exit readout through one dense toy Dory repeat."""

import numpy as np
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory


class _ExitReached(Exception):
    """Stop at the physical output, including when it precedes the seam."""


@torch.enable_grad()
def jacobian(cfg, weights, ids, loc, source, exit_layer, b):
    """Return [8,8] source, exit and per-row d(unit(exit) @ b)/d(source).

    The model and its backward operations use the original native precision.
    Normalization and the scalar readout use FP64, as do all returned arrays.
    No label, local prediction, output head or inter-row operation is required.
    """
    embedding = weights["model.embed_tokens.weight"]
    if (
        type(source) is not int
        or type(exit_layer) is not int
        or not 0 <= source < exit_layer < 52
        or len(cfg["layer_types"]) != 52
        or embedding.shape[1] != 8
        or embedding.dtype not in (torch.float32, torch.float64)
        or any(
            t.device.type != "cpu" or t.dtype != embedding.dtype
            for t in weights.values()
        )
        or torch.is_autocast_enabled("cpu")
        or torch.is_inference_mode_enabled()
        or not isinstance(b, np.ndarray)
        or b.shape != (8,)
        or b.dtype != np.float64
        or not np.isfinite(b).all()
        or any(
            not isinstance(t, torch.Tensor)
            or t.layout != torch.strided
            or t.device.type != "cpu"
            or t.dtype != torch.long
            for t in (ids, loc)
        )
        or ids.ndim != 2
        or len(ids) != 8
        or loc.shape != (8, 3)
        or (loc[:, 0] < 0).any()
        or (loc[:, 0] >= ids.size(1)).any()
        or (ids < 0).any()
        or (ids >= len(embedding)).any()
    ):
        raise ValueError(
            "Expected ordered toy Dory sites, CPU rows and one FP64 readout"
        )

    pos = torch.arange(8, device="cpu"), loc[:, 0]

    class Path(Dory):
        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j == source:
                # Replace only the endpoint. For an input-block source,
                # both operands of the loop input retain this dependence.
                self.h = out[pos].detach().requires_grad_(True)
                out = out.detach().clone()
                out[pos] = self.h
            if j == exit_layer:
                self.g = out[pos]
                raise _ExitReached
            return out

    # Reuse the unmodified recurrence and seam, including the residual path.
    net = Path(cfg, weights)
    try:
        net.finish(net.encode(ids), 1)
    except _ExitReached:
        pass
    else:
        raise RuntimeError("Missing physical exit")
    scores = F.normalize(net.g.double(), dim=1, eps=1e-12) @ torch.from_numpy(b.copy())
    # Each score depends only on its row, so this yields the eight diagonal
    # Jacobian blocks without materializing cross-row zeros.
    (grad,) = torch.autograd.grad(scores.sum(), net.h)
    if not all(torch.isfinite(t).all() for t in (net.h, net.g, scores, grad)):
        raise ArithmeticError("Nonfinite read or derivative")
    return tuple(t.detach().double().numpy() for t in (net.h, net.g, grad))
