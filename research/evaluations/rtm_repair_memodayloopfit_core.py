"""Frozen writes, standardized refinements and counterfactual feedback."""

import torch
from rtm_repair_memodaycausewrite_core import parts
from rtm_repair_memodaywriter_core import apply_ffn, center, predict


def initial(x, z, head, params, arm, signed):
    odd, even = parts(x, head, params)
    pair = z if arm == 2 else x
    mid, diff = center(pair)
    key = "avgZ" if arm == 2 else "avgX"
    sd = head[key + "_sd"]
    move = signed * (diff + sd * odd) + sd * even
    return mid, mid + move


def intervene(module, anchor, first, mode):
    if mode in ("two", "three"):
        mask = torch.ones(first.shape[:-1], dtype=torch.bool, device=first.device)
        return module(anchor, first, mask, 2 if mode == "two" else 3)
    if mode not in ("reset", "independent", "half"):
        raise ValueError("Unknown counterfactual")
    current = first
    rows = []
    for step in (2, 3):
        observed = current if mode == "half" else first
        phase = torch.full_like(first[..., :1], step / 3)
        budget = torch.full_like(phase, 0.75)
        latent = torch.tanh(
            module.encode(torch.cat([anchor, observed - anchor, phase, budget], dim=-1))
        )
        beta = 0.5 if mode == "half" else torch.sigmoid(module.gate(latent))
        before = first if mode == "independent" else current
        current = before + beta * (first + module.update(latent) - before)
        rows.append(current)
    return torch.stack(rows).mean(0) if mode == "independent" else current


def adjust(mid, first, module, head, arm, mode):
    if mode == "one":
        return first, None
    key = "avgZ" if arm == 2 else "avgX"
    loc, sd = head[key + "_loc"], head[key + "_sd"]
    a = ((mid - loc) / sd).expand_as(first)
    b = (first - loc) / sd
    extra = intervene(module, a, b, mode) - b
    return first + extra * sd, extra


def output(block, gemma, state, head, arm):
    value = apply_ffn(block, gemma, state) if arm == 0 else state
    return predict(value, head, "avgX" if arm == 1 else "avgZ")
