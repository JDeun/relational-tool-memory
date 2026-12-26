"""Evaluate a normalized linear head after a hypothetical paired Recall write."""

import torch


@torch.no_grad()
def projected(h, theta, gate):
    """Return one score per endpoint using only pairwise scalar contractions.

    The result equals normalize(h + write(h, gate)) @ theta[:-1] + theta[-1]
    in real arithmetic. Even a zero gate can differ in the last bits because
    the projection is evaluated before division by the norm.
    """
    if (
        not isinstance(h, torch.Tensor)
        or h.layout != torch.strided
        or h.device.type != "cpu"
        or h.dtype not in (torch.float32, torch.float64)
        or h.ndim != 2
        or not h.numel()
        or len(h) % 2
    ):
        raise ValueError("Expected nonempty paired CPU float32 or float64 states")
    rows, width = h.shape
    for vector, size in ((theta, width + 1), (gate, rows // 2)):
        if (
            not isinstance(vector, torch.Tensor)
            or vector.layout != torch.strided
            or vector.device.type != "cpu"
            or vector.dtype != h.dtype
            or vector.shape != (size,)
        ):
            raise ValueError("Expected matching CPU head and gate vectors")
    # Reductions avoid even a hidden-state-sized mask for finiteness.
    for tensor in (h, theta, gate):
        low, high = torch.aminmax(tensor)
        if not torch.isfinite(low) or not torch.isfinite(high):
            raise ValueError("Expected finite states, head and gate")
    if (gate.abs() > 1).any():
        raise ValueError("Expected gates in [-1, 1]")

    pairs = h.unflatten(0, (-1, 2))
    gram = torch.bmm(pairs, pairs.transpose(1, 2)).double()
    aa, ab, bb = gram[:, 0, 0], gram[:, 0, 1], gram[:, 1, 1]
    u, v = (h @ theta[:-1]).double().view(-1, 2).unbind(1)

    # Let D = a - b. The updated endpoints are a + tD and b - tD.
    dist2 = (aa + bb - 2 * ab).clamp_min(0)
    cap = 0.05 * torch.minimum(aa, bb).sqrt()
    clip = (cap / (0.5 * dist2.sqrt()).clamp_min(1e-30)).clamp_max(1)
    t = 0.5 * gate.double() * clip
    shift = t * (u - v)
    numerator = torch.stack((u + shift, v - shift), dim=1)
    shared = t.square() * dist2
    norm2 = torch.stack(
        (aa + 2 * t * (aa - ab) + shared, bb + 2 * t * (bb - ab) + shared),
        dim=1,
    )
    scores = numerator / norm2.clamp_min(0).sqrt().clamp_min(1e-12)
    scores = (scores.flatten() + theta[-1]).to(h.dtype)
    if not torch.isfinite(scores).all():
        raise ArithmeticError("Nonfinite projected orientation")
    return scores
