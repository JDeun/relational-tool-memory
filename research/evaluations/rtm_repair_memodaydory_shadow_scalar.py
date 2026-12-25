"""Read a small rank-one displacement from scalar products on CPU."""

import torch
import torch.nn.functional as F

_EPS = 1e-12
_LIMIT = 0.05001


def projected(h, amplitude, vector, theta):
    """Return unit(h_i + amplitude_i * vector) dot theta[:-1] plus bias.

    No displaced state or displacement matrix is constructed. All inputs
    share the same floating dtype. Inactive rows use the original batched
    readout exactly, even if the other rows have nonzero amplitudes.
    """
    if (
        not isinstance(h, torch.Tensor)
        or h.ndim != 2
        or min(h.shape) == 0
        or h.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Expected a nonempty FP32 or FP64 matrix")
    n, d = h.shape
    for tensor, shape in (
        (h, (n, d)),
        (amplitude, (n,)),
        (vector, (d,)),
        (theta, (d + 1,)),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != shape
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.dtype != h.dtype
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError("Expected matched, finite CPU inputs")

    unchanged = amplitude == 0
    if not vector.any():
        unchanged = torch.ones_like(unchanged)
    if unchanged.any():
        # Gathering just the inactive rows can change the matrix-vector
        # reduction order. Match both the shape and the native dtype.
        original = F.normalize(h, dim=1, eps=_EPS) @ theta[:-1] + theta[-1]
        if unchanged.all():
            if not torch.isfinite(original).all():
                raise ValueError("Nonfinite original readout")
            return original

    x, v, a, w = h.double(), vector.double(), amplitude.double(), theta.double()
    epsilon = torch.full_like(a, _EPS)
    if h.dtype == torch.float64:
        # For FP64 extremes use row-relative coordinates. Compute a*s_v/s_h
        # via mantissas to avoid a spurious overflow or underflow in a*s_v.
        scale = torch.maximum(x.amax(dim=1), -x.amin(dim=1))
        if ((scale == 0) & ~unchanged).any():
            raise ValueError("A zero state cannot receive a nonzero displacement")
        scale = torch.where(scale == 0, 1.0, scale)
        size = v.abs().max()
        x = x / scale[:, None]
        v = v / size
        am, ae = torch.frexp(a)
        vm, ve = torch.frexp(size)
        hm, he = torch.frexp(scale)
        a = torch.where(unchanged, 0.0, torch.ldexp(am * vm / hm, ae + ve - he))
        epsilon = epsilon / scale
    x2 = torch.einsum("ij,ij->i", x, x)
    v2 = v @ v
    if not (a.abs() * v2.sqrt() <= _LIMIT * x2.sqrt()).all():
        raise ValueError("Displacement exceeds relative norm limit")

    # The bound prevents cancellation: the new norm is at least
    # (1 - _LIMIT) times the original. Apply epsilon to the norm, not its square.
    length = (x2 + a * (2 * (x @ v) + a * v2)).sqrt()
    numerator = (x @ w[:-1]) + a * (v @ w[:-1])
    answer = (numerator / torch.maximum(length, epsilon) + w[-1]).to(h.dtype)
    if unchanged.any():
        answer = torch.where(unchanged, original, answer)
    if not torch.isfinite(answer).all():
        raise ValueError("Nonfinite scalar readout")
    return answer
