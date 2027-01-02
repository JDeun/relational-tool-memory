"""Inject a relation-selected report span before the frozen feed-forward block."""

from contextlib import contextmanager

import torch
from rtm_repair_memodayquerysign_train import QueryMemory


def summarize(states, positions):
    if states.ndim != 3 or positions.shape != (len(states), 3):
        raise ValueError("Misaligned report positions")
    a, b, end = positions.T
    if not torch.all((0 <= a) & (a < b) & (b < end) & (end < states.shape[1])):
        raise ValueError("Reports must precede the answer")
    first = torch.stack(
        [row[: i + 1].mean(0) for row, i in zip(states, a, strict=True)]
    )
    second = torch.stack(
        [row[i + 1 : j + 1].mean(0) for row, i, j in zip(states, a, b, strict=True)]
    )
    return first, second, states[torch.arange(len(states)), end]


class SpanMemory(QueryMemory):
    def delta(self, a, b, x, slots, tenant):
        if (
            not self.ready
            or slots.shape != (len(x),)
            or tenant.shape != slots.shape
            or not torch.all((slots >= 0) & (slots < 64) & (tenant >= 0) & (tenant < 2))
        ):
            raise ValueError("Invalid memory lookup")
        r = torch.where((self.relation[tenant, slots] > 0)[:, None], a, b)
        return r * (
            2
            * x.norm(dim=-1, keepdim=True)
            / r.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        )


@contextmanager
def write(block, mem, positions=None, slots=None, tenant=None):
    seen = []

    def keep(module, args):
        seen.append(args[0])

    def edit(module, args, out):
        if positions is None and slots is None and tenant is None:
            return out
        x = seen[-1] + out
        delta = mem.delta(*summarize(x, positions), slots, tenant)
        result = out.clone()
        result[torch.arange(len(x)), positions[:, 2]] += delta
        return result

    with (
        block.register_forward_pre_hook(keep),
        block.linear_attn.register_forward_hook(edit),
    ):
        yield
    if len(seen) != 1:
        raise ValueError("Missing or repeated attention call")
