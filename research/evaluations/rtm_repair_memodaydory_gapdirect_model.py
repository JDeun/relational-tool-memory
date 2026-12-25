"""Matched, scalar-only controls for the initial Dory paired gap write."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_gap_model import paired_gap


@torch.no_grad()
def gap_direct(net, ids, loc, params, enable, mode="soft"):
    """Read unedited margins once and add the gated direct correction at output."""
    if (
        net._active
        or net._marks is not None
        or net._routing is not None
        or net._edit is not None
        or net._agreement is not None
        or net._held is not None
        or net._equal_rows is not None
        or net._enabled_rows is not None
        or getattr(net, "_gap_request", None) is not None
    ):
        raise RuntimeError("Reentrant direct gap read")
    embedding = net.w["model.embed_tokens.weight"]
    d = embedding.shape[1]
    if (
        not isinstance(params, tuple)
        or len(params) != 3
        or any(
            not isinstance(p, torch.Tensor)
            or p.device != embedding.device
            or p.layout != torch.strided
            or p.dtype != embedding.dtype
            or not torch.isfinite(p).all()
            for p in params
        )
        or params[0].shape not in ((d + 1, 1), (2 * d + 1, 1))
        or params[1].shape != (1, 1)
        or params[2].shape != (1,)
        or params[2].item() <= 0
        or not isinstance(mode, str)
        or mode not in ("soft", "unit", "half")
    ):
        raise ValueError("Expected a bounded scalar endpoint map and a gap mode")
    if (
        not isinstance(enable, torch.Tensor)
        or enable.device.type != "cpu"
        or enable.layout != torch.strided
        or enable.dtype != torch.bool
        or enable.shape != (4,)
        or not isinstance(ids, torch.Tensor)
        or ids.layout != torch.strided
        or ids.ndim != 2
        or len(ids) != 8
        or not isinstance(loc, torch.Tensor)
        or loc.layout != torch.strided
        or loc.shape != (8, 3)
    ):
        raise ValueError("Expected four isolated pairs and four CPU boolean flags")
    try:
        tokens = net.prepare(ids, loc)
        if (
            (loc[:, 1] != loc[:, 2]).any()
            or (tokens < 0).any()
            or (tokens >= len(embedding)).any()
        ):
            raise ValueError("Expected valid tokens and a single report per row")
        pos = core.positions(loc)
        x = net.encode(tokens)
        xend = x[pos[:2]]
        report = x[pos[0], pos[2]]
        if not torch.isfinite(report).all():
            raise ArithmeticError("Nonfinite report endpoint")
        raw = core.margin(net, net.finish(x, 1, x), pos)
        step, gap, cap = paired_gap(
            xend, params, mode, report if params[0].shape[0] == 2 * d + 1 else None
        )
        active = enable.repeat_interleave(2)
        adjustment = step.squeeze(-1) * active
        scores = torch.where(active, raw + adjustment, raw)
        if not torch.isfinite(scores).all():
            raise ArithmeticError("Nonfinite direct gap margin")
        return scores, raw, adjustment, xend, report, gap, cap
    finally:
        net._clear()
