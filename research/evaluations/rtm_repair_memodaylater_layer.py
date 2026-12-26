"""Causal 17th block marker update. No question token may affect the write."""

from contextlib import contextmanager

import torch
from rtm_repair_memodaybranch_text import _piece
from rtm_repair_memodayquerysign_train import QueryMemory


class LaterMemory(QueryMemory):
    def shift(self, states, row, a, b, e, slots, tenant):
        if slots is None and tenant is None:
            return states
        if not self.ready or slots is None or tenant is None:
            raise ValueError("Unbound memory")
        if isinstance(tenant, int):
            tenant = torch.full_like(slots, tenant)
        if (
            states.ndim != 3
            or row.shape != (len(states),)
            or not torch.equal(row, torch.arange(len(states)))
            or any(t.shape != row.shape for t in (a, b, e, slots, tenant))
            or not torch.all((a >= 0) & (a < b) & (b < e) & (e < states.shape[1]))
            or not torch.all(
                (slots >= 0) & (slots < 64) & (tenant >= -1) & (tenant < 2)
            )
        ):
            raise ValueError("Noncausal marker or invalid memory address")
        s = self.relation[tenant.clamp_min(0), slots]
        s = torch.where(tenant == -1, 0.0, s)
        out = states.clone()
        out[row, e] = states[row, e] + s[:, None] * (
            (states[row, a] - states[row, b]) / 2
        )
        return out


@contextmanager
def edit(block, row, apos, bpos, epos, mem, slots, tenant):
    seen = []

    def write(module, args, output):
        seen.append(1)
        return mem.shift(output, row, apos, bpos, epos, slots, tenant)

    with block.register_forward_hook(write):
        yield
    if seen != [1]:
        raise ValueError("Expected one write at block 17")


def prompt(tok, slot, question, reports):
    a, b = reports
    left = _piece(tok, "A: " + str(a), first=True)
    right = _piece(tok, "\nB: " + str(b))
    marker = _piece(tok, "\n기록:" if slot % 2 else "\nRecord:")
    suffix = _piece(
        tok,
        f"\n질문: {question}\n답:" if slot % 2 else f"\nQuestion: {question}\nAnswer:",
    )
    if not all((left, right, marker, suffix)):
        raise ValueError("Empty prompt segment")
    return left + right + marker, suffix, len(left) - 1, len(left) + len(right) - 1
