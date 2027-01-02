"""Reflect paired writes across the span of a probe and both source states."""

import torch


def _scale(x):
    """Extract a positive scale per vector, including for zero and tiny rows."""
    peak = x.abs().amax(dim=-1, keepdim=True)
    return torch.where(peak > 0, peak, torch.ones_like(peak))


def _unit(x):
    scaled = x / _scale(x)
    length = scaled.norm(dim=-1, keepdim=True)
    return scaled / torch.where(length > 0, length, torch.ones_like(length))


@torch.no_grad()
def reflect(state, step, probe):
    """Return reflected steps and retained ranks for consecutive CPU row pairs.

    Normalize and orthogonalize in float64. A residual at most 1e-12 after
    two passes is treated as dependent, in probe, first, second order.
    """
    if (
        not isinstance(state, torch.Tensor)
        or state.ndim != 2
        or not len(state)
        or len(state) % 2
        or state.shape[1] < 4
        or state.dtype not in (torch.float32, torch.float64)
        or any(
            not isinstance(v, torch.Tensor)
            or v.device.type != "cpu"
            or v.layout != torch.strided
            or v.dtype != state.dtype
            or not torch.isfinite(v).all()
            for v in (state, step, probe)
        )
        or step.shape != state.shape
        or probe.shape != (state.shape[1],)
        or not probe.any()
    ):
        raise ValueError("Expected finite paired CPU states, steps and a nonzero probe")

    n = len(state) // 2
    rank = torch.zeros(n, dtype=torch.int64, device="cpu")
    basis = []
    for x in (probe.expand(n, -1), state[::2], state[1::2]):
        q = _unit(x.double())
        # Modified Gram-Schmidt with a second pass. Dropped columns stay
        # zero so each pair can have its own rank within the same batch.
        for _ in range(2):
            for u in basis:
                q = q - (q * u).sum(dim=-1, keepdim=True) * u
        length = q.norm(dim=-1, keepdim=True)
        if not torch.isfinite(length).all():
            raise ArithmeticError("Nonfinite basis residual")
        keep = length > 1e-12
        rank = rank + keep.squeeze(1)
        basis.append(torch.where(keep, q / length.clamp_min(1e-12), 0.0))

    # Apply the same projector to both rows without constructing a d by d map.
    write = step.double().unflatten(0, (n, 2))
    scale = _scale(write)
    scaled = write / scale
    projected = torch.zeros_like(scaled)
    for u in basis:
        axis = u[:, None, :]
        projected = projected + (scaled * axis).sum(dim=-1, keepdim=True) * axis
    reflected = ((2 * projected - scaled) * scale).flatten(0, 1).to(state.dtype)
    if not torch.isfinite(reflected).all():
        raise ArithmeticError("Unrepresentable reflected step")
    return reflected, rank
