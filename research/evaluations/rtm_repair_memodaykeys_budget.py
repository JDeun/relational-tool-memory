"""Analytical follow-up only. No R8541–45 prediction calls this module."""

import torch


def split_mass(source_scores, budget):
    """Allocate a supplied fraction to memories. Preserve their relative odds."""
    if not source_scores.is_floating_point() or source_scores.size(-1) != 2:
        raise ValueError("Expected two floating-point memory scores")
    if (
        budget.shape != source_scores.shape[:-1]
        or budget.device != source_scores.device
        or budget.dtype != source_scores.dtype
        or not torch.isfinite(source_scores).all()
        or not ((budget >= 0) & (budget <= 1)).all()
    ):
        raise ValueError("Expected one finite probability per head and request")
    g = budget[..., None]
    return torch.cat((1 - g, g * source_scores.softmax(-1)), dim=-1)


def normalized_logits(text, source_scores, budget):
    """Explicit softmax equivalent with exactly masked endpoints.

    Text includes the original causal mask. A head must have at least one
    visible text token. The budget is a control input, not a learned policy.
    """
    split_mass(source_scores, budget)
    if (
        text.shape[:-1] != budget.shape
        or text.shape[-1] == 0
        or text.device != budget.device
        or text.dtype != budget.dtype
        or not torch.isfinite(text.logsumexp(-1)).all()
    ):
        raise ValueError("Invalid masked text scores")

    def log_weight(g):
        return g.masked_fill(g == 0, 1).log().masked_fill(g == 0, -torch.inf)

    g = budget[..., None]
    return torch.cat(
        (
            text.log_softmax(-1) + log_weight(1 - g),
            source_scores.log_softmax(-1) + log_weight(g),
        ),
        -1,
    )
