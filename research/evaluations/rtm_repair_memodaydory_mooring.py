"""MOORING. Finite-horizon planning before any setting-11 answer is observed."""

from typing import NamedTuple

import torch

CRITERIA = ("H", "J", "balanced")
POLICIES = ("none", "first", "second", "both", "fixed", "greedy", "adaptive")
COST = 1 / 16
TOL = 1e-12


class Plan(NamedTuple):
    """Columns index counterfactual replies 00, 01, 10, 11.

    The mask encodes probes made (2 for first, 1 for second).
    Root codes are 0 for stopping, 1 for first and 2 for second.
    """

    action: torch.Tensor
    mask: torch.Tensor
    root: torch.Tensor


def _best(x, *tie):
    """Lexicographic maximization with tolerance, followed by the lowest index."""
    ok = x >= x.amax(-1, keepdim=True) - TOL
    for field in tie:
        high = field.masked_fill(~ok, -torch.inf).amax(-1, keepdim=True)
        ok = ok & (field >= high - TOL)
    return ok.long().argmax(-1)


def _terminal(p, criterion):
    # An action earns 1, 1/2 or 0 according as both, one or neither bit matches.
    # Its opposite in the 00,01,10,11 ordering is at the reversed index.
    h = (1 + p - p.flip(-1)) / 2
    if criterion == "H":
        value = h
        pick = _best(h, p)
    elif criterion == "J":
        value = p
        pick = _best(p, h)
    elif criterion == "balanced":
        value = (h + p) / 2
        pick = _best(value, h, p)
    else:
        raise ValueError("Unknown joint decision criterion")
    return pick, value.gather(-1, pick.unsqueeze(-1)).squeeze(-1)


def _branches(x):
    """Expand four information sets to their compatible response columns."""
    return torch.stack(
        (
            x[:, :1].expand(-1, 4),
            x[:, 1:3].repeat_interleave(2, 1),
            x[:, 3:5].repeat(1, 2),
            x[:, 5:],
        ),
        dim=1,
    )


def _select(action, mask, index):
    idx = index[:, None, None].expand(-1, 1, 4)
    # The fixed two-probe set has one canonical order, first then second.
    root = index.masked_fill(index == 3, 1)
    return Plan(action.gather(1, idx)[:, 0], mask.gather(1, idx)[:, 0], root)


@torch.no_grad()
def plans(dist, criterion):
    """Plan for [N, possible 11 reply, output pair] without a realized-reply input."""
    if (
        dist.ndim != 3
        or dist.shape[1:] != (4, 4)
        or dist.dtype != torch.float64
        or dist.device.type != "cpu"
    ):
        raise ValueError("Expected a CPU double tensor [N,4,4]")
    if not (
        dist.isfinite().all()
        and (dist >= -TOL).all()
        and ((dist.sum(-1) - 1).abs() <= 1e-9).all()
    ):
        raise ValueError("Invalid output-pair distribution")
    grid = dist.unflatten(1, (2, 2))
    beliefs = torch.cat(
        (dist.mean(1, keepdim=True), grid.mean(2), grid.mean(1), dist), 1
    )
    # States are ??, 0?, 1?, ?0, ?1, 00, 01, 10, 11.
    decisions, utility = _terminal(beliefs, criterion)
    actions = _branches(decisions)
    values = _branches(utility)
    mask = actions.new_tensor([0, 2, 1, 3])[None, :, None].expand_as(actions)
    counts = dist.new_tensor([0, 1, 1, 2])
    fixed_net = values.mean(-1) - COST * counts
    # Equal-cost order already matches tie rules for noncontingent choices.
    fixed = _best(fixed_net)
    immediate = _best(fixed_net[:, :3])

    # Once one reply is seen, continuation depends on that reply only.
    # The second probe averages over the *two* remaining possible worlds.
    full = utility[:, 5:].unflatten(1, (2, 2))
    after_first = (full.mean(2) - COST > utility[:, 1:3] + TOL).repeat_interleave(2, 1)
    after_second = (full.mean(1) - COST > utility[:, 3:5] + TOL).repeat(1, 2)
    ask = torch.stack((torch.zeros_like(after_first), after_first, after_second), 1)
    contingent_actions = torch.where(ask, actions[:, 3:], actions[:, :3])
    contingent_masks = torch.where(ask, mask[:, 3:], mask[:, :3])
    contingent_values = torch.where(ask, values[:, 3:], values[:, :3])
    checks = counts[:3] + ask.double().mean(-1)
    adaptive = _best(contingent_values.mean(-1) - COST * checks, -checks)
    out = {}
    for i, name in enumerate(POLICIES[:4]):
        root = 1 if i == 3 else i
        out[name] = Plan(
            actions[:, i], mask[:, i], actions.new_full((len(dist),), root)
        )
    out["fixed"] = _select(actions, mask, fixed)
    out["greedy"] = _select(contingent_actions, contingent_masks, immediate)
    out["adaptive"] = _select(contingent_actions, contingent_masks, adaptive)
    return out


def consensus(confirmed):
    """Given the both-probes plan, return [N,2] bits with -1 for each abstention."""
    bits = (confirmed.action[..., None] >> confirmed.action.new_tensor([1, 0])) & 1
    first = bits[:, 0]
    return first.masked_fill((bits != first[:, None]).any(1), -1)
