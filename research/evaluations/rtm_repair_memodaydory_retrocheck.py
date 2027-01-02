"""Independent final reads after replaying all single-token Dory edits."""

import torch
from rtm_repair_memodaydory_model import parallel, recurrent

_ATOL = {torch.float64: 1e-9, torch.float32: 5e-5}


def _tensor(x, shape, dtype, *, finite=True):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or x.layout != torch.strided
        or x.shape != shape
        or x.dtype != dtype
        or (finite and not torch.isfinite(x).all())
    ):
        raise ValueError(f"Expected a finite CPU {dtype} tensor with shape {shape}")


def _dimensions(q, k, v, log_g, beta):
    if (
        not isinstance(q, torch.Tensor)
        or q.ndim != 4
        or q.dtype not in _ATOL
        or not isinstance(v, torch.Tensor)
        or v.ndim != 5
    ):
        raise ValueError("Expected float32 or float64 queries and values")
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    if min(b, t, h, d, m, n, f) < 1 or n % h:
        raise ValueError("Expected nonempty sequences and whole value-head groups")
    _tensor(q, (b, t, h, d), q.dtype)
    _tensor(k, (b, t, m, h, d), q.dtype)
    _tensor(v, (b, t, m, n, f), q.dtype)
    _tensor(log_g, (b, t, n), q.dtype)
    _tensor(beta, (b, t, m, n), q.dtype)
    return b, t, n, f


@torch.no_grad()
def expanded(q, k, v, log_g, beta, backend=recurrent):
    """Replay skip, half, reverse, blank and restore in one enlarged batch."""
    b, t, n, f = _dimensions(q, k, v, log_g, beta)

    def copies(x):
        return x[:, None, None].expand(b, 5, t, *x.shape[1:]).clone()

    # After choosing a mode the two time axes are edit position and token.
    # Their diagonal addresses every update at that position, with decay intact.
    weights = copies(beta)
    values = copies(v)
    weights[:, 0].diagonal(dim1=1, dim2=2).zero_()
    weights[:, 1].diagonal(dim1=1, dim2=2).mul_(0.5)
    values[:, 2].diagonal(dim1=1, dim2=2).neg_()
    values[:, 3].diagonal(dim1=1, dim2=2).zero_()
    blocks = (copies(q), copies(k), values, copies(log_g), weights)
    replay = backend(*(x.flatten(0, 2) for x in blocks))
    _tensor(replay, (b * 5 * t, t, n, f), q.dtype, finite=False)
    result = replay[:, -1].reshape(b, 5, t, n, f).contiguous()
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite last output")
    return result


@torch.no_grad()
def verify(inputs, predicted):
    """Compare predicted final reads with both full replays and the unedited read."""
    if not isinstance(inputs, tuple) or len(inputs) != 5:
        raise ValueError("Expected a tuple of five model inputs")
    b, t, n, f = _dimensions(*inputs)
    dtype = inputs[0].dtype
    _tensor(predicted, (b, 5, t, n, f), dtype)
    errors = {}
    for key, backend in (("recurrent", recurrent), ("parallel", parallel)):
        replay = expanded(*inputs, backend=backend)
        errors[key] = (predicted - replay).abs().max().item()
    original = recurrent(*inputs)
    _tensor(original, (b, t, n, f), dtype)
    errors["restored"] = (predicted[:, 4] - original[:, -1:]).abs().max().item()
    for key, value in errors.items():
        if not value <= _ATOL[dtype]:
            raise ValueError(f"{key} maximum absolute error exceeds tolerance")
    return errors
