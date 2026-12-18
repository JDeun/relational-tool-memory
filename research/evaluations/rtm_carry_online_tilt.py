"""R2088. Bounded log odds applied only to cohorts recovered by a given check."""

import torch


def project(scores, mass, hit, keep, steps, latest=False):
    while steps.ndim < scores.ndim:
        steps = steps.unsqueeze(-2)
    seen = steps[..., None, :] <= torch.arange(64, device=scores.device)[:, None]
    if latest:
        seen = seen & ~torch.cat(
            (seen[..., 1:], torch.zeros_like(seen[..., :1])), dim=-1
        )
    # For cohort j, sum writes j through the most recent check. The cohort
    # after the last check is always in the unchanged part of the distribution.
    current = seen * scores[..., None, :]
    cumulative = torch.flip(torch.flip(current, (-1,)).cumsum(-1), (-1,))
    change = torch.expm1(cumulative.tanh())
    return (keep + (change * hit).sum(-1)) / (1 + (change * mass).sum(-1))
