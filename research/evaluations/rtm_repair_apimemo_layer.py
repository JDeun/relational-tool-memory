"""Detached, replaceable records. Only the two result slots and their final delimiter are writable."""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch

WIDTH = 18


# Text, individual copy, shared residual, first receipt index, second receipt index.
def design():
    rows = [(0, 0, 0, 0, 0)]
    for text, copy, pool, kind in [
        (1, 0, 0, "all"),
        (0, 1, 0, "all"),
        (0, 0, 1, "all"),
        (0, 1, 1, "all"),
        (1, 0, 1, "all"),
        (0, 1, 1, "first"),
        (0, 1, 1, "second"),
        (1, 0, 0, "first"),
        (1, 0, 0, "second"),
        (0, 1, 1, "reverse"),
        (1, 0, 0, "reverse"),
        (0, 1, 1, "repair"),
    ]:
        for k in (1, 2):
            a = 0 if kind == "second" else 3 - k if kind == "reverse" else k
            b = 0 if kind == "first" else k
            rows.append((text, copy, pool, a, b))
    return np.array(rows)


@dataclass(frozen=True)
class RecordBank:
    individual: torch.Tensor
    residual: torch.Tensor

    def read(self, items, keys):
        if len(keys) != 2 or not any(keys) or any(k not in (0, 1, 2) for k in keys):
            raise ValueError("Invalid receipt index")
        vectors = [None, None]
        changes = []
        for slot, k in enumerate(keys):
            if k:
                vectors[slot] = self.individual[items, slot, k - 1]
                changes.append(self.residual[items, slot, k - 1])
        return vectors, torch.stack(changes).mean(0)


def write_spans(x, loc, vectors):
    if x.dtype != torch.float32 or x.ndim != 3:
        raise ValueError("Expected unsliced residual stream")
    y = x.clone()
    rows = torch.arange(len(x), device=x.device)[:, None]
    offsets = torch.arange(WIDTH, device=x.device)[None, :]
    moves = x.new_zeros((len(x), 2))
    for j, record in enumerate(vectors):
        if record is None:
            continue
        col = loc[:, j, None] + offsets
        old = x[rows, col]
        if old.shape != record.shape:
            raise ValueError("Invalid stored item width")
        y[rows, col] = record
        moves[:, j] = (record - old).flatten(1).norm(dim=1)
    return y, moves


def write_summary(x, loc, delta):
    y = x.clone()
    rows = torch.arange(len(x), device=x.device)
    pos = loc[:, 2]
    y[rows, pos] += delta
    return y, (y[rows, pos] - x[rows, pos]).norm(dim=1)


def apply(net, x, ids, blocks, loc, bank, items, spec):
    _, copy, pool, a, b = map(int, spec)
    trace = torch.zeros((len(x), 3), device=x.device)
    seen = set()
    if copy or pool:
        vectors, delta = bank.read(items, (a, b))

    def hook(stage):
        def edit(module, args):
            h = args[0]
            if stage in seen or h.shape[:2] != x.shape:
                raise ValueError("Unexpected model state")
            seen.add(stage)
            if stage == 0:
                z, trace[:, :2] = write_spans(h, loc, vectors)
            else:
                z, trace[:, 2] = write_summary(h, loc, delta)
            return (z, *args[1:])

        return edit

    with ExitStack() as stack:
        for j, enabled in enumerate((copy, pool)):
            if enabled:
                stack.enter_context(blocks[j].register_forward_pre_hook(hook(j)))
        out = (
            net(input_ids=x, use_cache=False, logits_to_keep=1)
            .logits[:, -1, ids]
            .float()
        )
    if len(seen) != copy + pool:
        raise ValueError("Missed intervention")
    return out, trace
