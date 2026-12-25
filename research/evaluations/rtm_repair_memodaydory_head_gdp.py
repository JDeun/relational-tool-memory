"""CPU grouped delta-rule prefill with shared key products and bounded scratch."""

import math

import torch
from rtm_repair_memodaydory_model import unit


def _inputs(q, k, v, log_g, beta, last, block):
    if (
        type(block) is not int
        or block < 1
        or any(
            not isinstance(x, torch.Tensor)
            or x.layout != torch.strided
            or x.device.type != "cpu"
            or x.dtype != q.dtype
            or not x.numel()
            for x in (q, k, v, log_g, beta)
        )
        or q.dtype not in (torch.float32, torch.float64)
        or q.ndim != 4
        or v.ndim != 5
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError(
            "Expected nonempty, matching FP32/64 CPU tensors and a positive block size"
        )
    b, t, h, d = q.shape
    m, n, _ = v.shape[2:]
    if (
        n % h
        or v.shape[:2] != (b, t)
        or k.shape != (b, t, m, h, d)
        or log_g.shape != (b, t, n)
        or beta.shape != (b, t, m, n)
    ):
        raise ValueError("Incompatible time, key and value dimensions")
    if last is not None and (
        not isinstance(last, torch.Tensor)
        or last.layout != torch.strided
        or last.dtype != torch.long
        or last.device.type != "cpu"
        or last.shape != (b,)
        or (last < 0).any()
        or (last >= t).any()
    ):
        raise ValueError("Expected one valid CPU int64 endpoint per sequence")


def _masked(x, pad):
    if pad is None:
        return x
    return x.masked_fill(pad.reshape(*pad.shape, *([1] * (x.ndim - 2))), 0)


def _solve(gram, cross, value, logs, beta, last, heads, scratch):
    b, t, m, n, f = value.shape
    group = n // heads
    length = t * m
    queries = cross.shape[-2]
    # Clock increments occur once per token, independently for each value head.
    # Within the same token the causal substeps have unit relative decay.
    clock = logs.transpose(1, 2).reshape(b, heads, group, t).cumsum(-1)
    dist = clock[..., None] - clock.unsqueeze(-2)
    if scratch:
        dist.clamp_max_(0).exp_().tril_()
    else:
        dist = dist.clamp_max(0).exp().tril()
    # Only the Gram product lacks the value-head axis. Each triangular
    # system must still use its own beta, decay, and right hand side.
    weights = beta.reshape(b, length, heads, group).permute(0, 2, 3, 1).unsqueeze(-1)
    values = value.reshape(b, length, heads, group, f).permute(0, 2, 3, 1, 4)
    lhs = (gram.view(b, heads, 1, t, m, t, m) * dist[..., :, None, :, None]).reshape(
        b, heads, group, length, length
    )
    if scratch:
        lhs.mul_(weights).tril_(diagonal=-1)
    else:
        lhs = (lhs * weights).tril(diagonal=-1)
    if scratch:
        # Match solve_triangular's column-major result layout when reusing
        # the private right-hand side, avoiding a transposed solve.
        rhs = value.new_empty((b, heads, group, f, length)).transpose(-2, -1)
        torch.mul(weights, values, out=rhs)
        torch.linalg.solve_triangular(
            lhs, rhs, upper=False, unitriangular=True, out=rhs
        )
        residual = rhs
    else:
        rhs = weights * values
        residual = torch.linalg.solve_triangular(
            lhs, rhs, upper=False, unitriangular=True
        )
    del lhs, rhs, weights, values
    if last is not None:
        index = last.view(b, 1, 1, 1, 1).expand(b, heads, group, 1, t)
        dist = dist.gather(-2, index)
    # dist is already causal at token resolution. This includes all m
    # Householder updates of the query token itself.
    attention = (cross.view(b, heads, 1, queries, t, m) * dist[..., None]).reshape(
        b, n, queries, length
    )
    return attention @ residual.reshape(b, n, length, f)


def grouped(q, k, v, log_g, beta, *, last=None, block=2):
    """Match parallel GDP for adjacent groups of n/h value heads per key.

    Inputs are q [B,T,H,D], k [B,T,M,H,D], v [B,T,M,N,F],
    log_g [B,T,N], beta [B,T,M,N] on CPU in a common FP32/64 dtype.
    Return [B,T,N,F], or [B,N,F] for zero-based int64 endpoints last[B].
    """
    _inputs(q, k, v, log_g, beta, last, block)
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    repeats = n // h
    scratch = not torch.is_grad_enabled() or not any(
        x.requires_grad for x in (q, k, v, log_g, beta)
    )
    pad = None
    if last is not None:
        t = int(last.max()) + 1
        pad = torch.arange(t, device=q.device) > last[:, None]
        q = q[torch.arange(b, device=q.device), last][:, None]
    out = q.new_empty((b, q.shape[1], n, f))
    # Avoid a full value-head distance buffer even for oversized block
    # requests. For a single key head split the value group, not the Gram.
    key_step = min(block, max(1, h - 1))
    for start in range(0, h, key_step):
        end = min(start + key_step, h)
        heads = end - start
        keys = unit(_masked(k[:, :t, :, start:end], pad))
        keys = keys.reshape(b, t * m, heads, d).transpose(1, 2).contiguous()
        queries = unit(q[:, :, start:end]).transpose(1, 2).contiguous()
        transpose = keys.transpose(-1, -2)
        gram = keys @ transpose
        cross = queries @ transpose
        del keys, queries, transpose
        step = heads * repeats if h > 1 else (n + 1) // 2
        for i in range(start * repeats, end * repeats, step):
            j = min(i + step, end * repeats)
            result = _solve(
                gram,
                cross,
                _masked(v[:, :t, :, i:j], pad),
                _masked(log_g[:, :t, i:j], pad),
                _masked(beta[:, :t, :, i:j], pad),
                last,
                heads,
                scratch,
            )
            out[:, :, i:j] = result.transpose(1, 2)
            del result
        del gram, cross
    out = out / math.sqrt(d) if not scratch else out.div_(math.sqrt(d))
    if not torch.isfinite(out).all():
        raise ArithmeticError("Nonfinite grouped GDP result")
    return out if last is None else out[:, 0]
