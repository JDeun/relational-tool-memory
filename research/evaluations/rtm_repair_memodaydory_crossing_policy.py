"""Conditional layer-42 writes with an identical rule on unresolved evidence."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_bridge_model import _polarity
from rtm_repair_memodaydory_contrast_model import gate as rule_gate
from rtm_repair_memodaydory_recall_model import _write, features

MODES = ("learned", "plain", "reverse", "direct", "bypass", "zero", "off")


@torch.no_grad()
def plan(h, probe, shared, weight, theta, mode):
    """Return relation gate, actual write, readout-only residual, scalar shift."""
    if (
        not isinstance(mode, str)
        or mode not in MODES
        or not isinstance(h, torch.Tensor)
        or h.ndim != 2
        or h.shape[0] != 8
        or not h.shape[1]
        or h.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Expected eight CPU endpoint states and a crossing mode")
    w = h.shape[1]
    for x, shape, dtype in (
        (h, (8, w), h.dtype),
        (probe, (8,), h.dtype),
        (weight, (2 * w + 2,), h.dtype),
        (theta, (w + 1,), h.dtype),
        (shared, (4,), torch.bool),
    ):
        if (
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.layout != torch.strided
            or x.shape != shape
            or x.dtype != dtype
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Incompatible states, shared flags or coefficients")
    r = features(h) @ (torch.zeros_like(weight) if mode == "zero" else weight)
    o = F.normalize(h, dim=-1, eps=1e-12) @ theta[:-1] + theta[-1]
    if not torch.isfinite(r).all() or not torch.isfinite(o).all():
        raise ArithmeticError("Nonfinite layer-42 evidence")
    g = torch.where(r.abs() >= 0.25, r.clamp(-1, 1), 0.0)
    uncertain = o.abs() < 0.25
    fallback = (g == 0).repeat_interleave(2) & uncertain
    actual = torch.zeros_like(h)
    if mode != "off" and fallback.any():
        # Do not pair singletons again. The rule uses both original states.
        rule = torch.where(shared, -1.0, rule_gate(probe)[::2])
        actual[fallback] = _write(h, rule)[fallback]
    shift = torch.zeros_like(o)
    shadow = torch.zeros_like(h)
    both = uncertain.view(4, 2).all(1) & (g != 0)
    if mode in ("learned", "reverse", "bypass", "direct") and both.any():
        p = _polarity(o, g, both)
        if mode == "direct":
            shift = 0.4 * g.abs().repeat_interleave(2) * p
        else:
            radius = h.norm(dim=-1)
            budget = 0.05 * torch.minimum(radius[::2], radius[1::2]) * g.abs()
            direction = F.normalize(theta[:-1], dim=0, eps=1e-12)
            step = (budget.repeat_interleave(2) * p)[:, None] * direction
            if mode == "bypass":
                shadow = step
            else:
                active = both.repeat_interleave(2)
                actual[active] = step[active] if mode == "learned" else -step[active]
    if not torch.isfinite(actual).all() or not torch.isfinite(shadow).all():
        raise ArithmeticError("Nonfinite crossing edit")
    return g, actual, shadow, shift
