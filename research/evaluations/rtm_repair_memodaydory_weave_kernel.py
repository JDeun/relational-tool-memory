"""Permutation-invariant direct kernel reads of paired episodic observations."""

import torch
import torch.nn.functional as F

SHAPES = {
    "x": (192, 12),
    "keys": (192, 5, 12),
    "opposite": (192, 5, 12),
    "bits": (192, 5, 3),
    "signs": (192, 5, 2),
}


def _features(episode):
    if not isinstance(episode, dict) or episode.keys() != SHAPES.keys():
        raise ValueError("Expected the five episodic fields")
    for name, shape in SHAPES.items():
        tensor = episode[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.float64
            or tensor.layout != torch.strided
            or tensor.shape != shape
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"Invalid FP64 episode field {name}")
    x = episode["x"][:, None]
    if any(tensor.device != x.device for tensor in episode.values()):
        raise ValueError("Expected a common episode device")
    bits, signs = episode["bits"], episode["signs"]
    if not (bits.abs() == 1).all() or not (signs.abs() == 1).all():
        raise ValueError("Match patterns and outcomes must be signed")
    # Lexicographic order on the three relative matches. No tool or slot IDs.
    codes = 4 * bits[..., 0] + 2 * bits[..., 1] + bits[..., 2]
    ordered, order = codes.sort(dim=1)
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError("Expected five distinct match patterns per query")
    rows = torch.arange(len(x), device=x.device)[:, None]
    logic = torch.cat((bits, signs, signs.prod(-1, keepdim=True)), dim=-1)
    key, opposite = episode["keys"], episode["opposite"]
    cosines = torch.stack(
        [
            F.cosine_similarity(a, b, dim=-1)
            for a, b in ((x, key), (x, opposite), (key, opposite))
        ],
        dim=-1,
    )
    states = torch.cat((logic, cosines), dim=-1)
    return {
        "logicKernel": logic[rows, order].flatten(1),
        "stateKernel": states[rows, order].flatten(1),
    }


def _kernel(a, b):
    dist = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
    return torch.exp(-dist.square() / a.shape[1])


@torch.no_grad()
def predict(episode, y, t):
    """Fit both dual ridge controls on seven tools and return the held 24 rows."""
    if (
        type(t) is not int
        or t not in range(8)
        or not isinstance(y, torch.Tensor)
        or y.layout != torch.strided
        or y.dtype != torch.bool
        or y.shape != (8, 6, 2)
    ):
        raise ValueError(
            "Expected a held tool and Boolean labels by tool, context and setting"
        )
    features = _features(episode)
    if y.device != features["logicKernel"].device:
        raise ValueError("Expected labels on the episode device")
    train = torch.arange(8, device=y.device) != t
    # Select the training tools before copying labels along the language axis.
    signed = y[train][:, :, None, :].expand(-1, -1, 2, -1).reshape(-1).double() * 2 - 1
    penalty = torch.eye(len(signed), dtype=torch.float64, device=y.device)
    result = {}
    for name, values in features.items():
        tools = values.reshape(8, 24, -1)
        rows = tools[train].flatten(0, 1)
        alpha = torch.linalg.solve(_kernel(rows, rows) + penalty, signed)
        result[name] = _kernel(tools[t], rows) @ alpha
    return result
