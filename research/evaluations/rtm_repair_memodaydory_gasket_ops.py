"""GASKET. Decay-free triangular systems, optionally reusing key heads and state."""

import math

import rtm_repair_memodaydory_model as model
import torch


def _scales(log_g):
    """Return s_t = exp(a-c_t) and a, with clock zero at the first token.

    The first decay applies only to incoming state. At most 32 log units
    of within-block variation keep both scales and their inverses bounded.
    """
    clock = torch.zeros_like(log_g, dtype=torch.float64)
    clock[:, 1:] = log_g[:, 1:].cumsum(1, dtype=torch.float64)
    if clock[:, -1].amin().item() < -32:
        return None
    a = clock[:, -1] * 0.5
    return (a[:, None] - clock).exp().to(log_g.dtype), a


def _block(q, k, v, log_g, beta, scales, shared, state, carry):
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    length = t * m
    s, a = scales
    keys = model.unit(k).reshape(b, length, h, d).transpose(1, 2)
    query = model.unit(q).transpose(1, 2)
    if not shared:
        keys = keys.repeat_interleave(n // h, dim=1)
        query = query.repeat_interleave(n // h, dim=1)
        h = n
    g = n // h
    # Work in groups of g adjacent value heads sharing a key head. The
    # lower triangle of the Gram matrix is independent of the clock.
    weight = (
        beta.reshape(b, length, h, g).permute(0, 2, 3, 1).contiguous().unsqueeze(-1)
    )
    transpose = keys.transpose(-2, -1)
    gram = (keys @ transpose).unsqueeze(2)
    lhs = gram.mul_(weight) if g == 1 else gram * weight
    del gram

    # Solve for innovations z_i = s_i r_i. For earlier updates j < i,
    # s_i exp(c_i-c_j) r_j = z_j, including updates at the same token.
    if state is None:
        rhs = (beta * s[:, :, None, :]).unsqueeze(-1) * v
    else:
        # Base is kappa times the incoming state after this block's first
        # decay, with kappa=exp(a). Keep distinct scales for all value heads.
        gain = (a + log_g[:, 0]).exp().to(v.dtype)
        base = (state.reshape(b, h, d, g, f) * gain.reshape(b, h, 1, g, 1)).reshape(
            b, h, d, g * f
        )
        predicted = (keys @ base).transpose(1, 2).reshape(b, t, m, n, f)
        rhs = beta.unsqueeze(-1) * (s[:, :, None, :, None] * v - predicted)
    rhs = rhs.reshape(b, length, h, g, f).permute(0, 2, 3, 1, 4)
    # unitriangular=True ignores both the diagonal and the unused upper
    # triangle. No extra masked copy of the Gram matrix is needed.
    z = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
    del lhs, rhs
    packed = z.transpose(2, 3).reshape(b, h, length, g * f)
    del z
    # A query observes all m innovations at its own token.
    mask = (
        torch.arange(length, device=q.device) // m
        > torch.arange(t, device=q.device)[:, None]
    )
    attention = (query @ transpose).masked_fill_(mask, 0)
    read = attention @ packed
    if state is not None:
        read = read + query @ base
    output = read.transpose(1, 2).reshape(b, t, n, f) / (math.sqrt(d) * s[..., None])

    outgoing = None
    if carry:
        update = transpose @ packed
        if state is not None:
            update = update + base
        outgoing = (
            update.reshape(b, h, d, g, f) / s[:, -1].reshape(b, h, 1, g, 1)
        ).reshape(b, h, d, g * f)
    return output, outgoing


def solve(mode, q, k, v, log_g, beta):
    """Return [batch, time, value heads, value width], as in model.parallel."""
    if mode == "baseline":
        return model.parallel(q, k, v, log_g, beta)
    if mode not in ("scaled", "shared", "chunk"):
        raise ValueError("Unknown GASKET mode")
    if not torch.isfinite(log_g).all() or (log_g > 0).any():
        # Increasing clocks would activate the original pairwise clamp.
        return model.parallel(q, k, v, log_g, beta)
    t = q.size(1)
    width = 32 if mode == "chunk" else t
    blocks = []
    for start in range(0, t, width):
        part = slice(start, min(start + width, t))
        scales = _scales(log_g[:, part])
        if scales is None:
            return model.parallel(q, k, v, log_g, beta)
        blocks.append((part, scales))
    state = None
    pieces = []
    for part, scales in blocks:
        out, state = _block(
            q[:, part],
            k[:, part],
            v[:, part],
            log_g[:, part],
            beta[:, part],
            scales,
            mode != "scaled",
            state,
            part.stop < t,
        )
        pieces.append(out)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
