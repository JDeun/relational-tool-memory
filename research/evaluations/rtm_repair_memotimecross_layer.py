"""Apply conditional evidence only to the rows admitted by the new gate."""

import numpy as np
import torch
from rtm_repair_memobindroles_layer import pool
from rtm_repair_memopair_support import table
from rtm_repair_memoplaceone_layer import _hidden, _write

SCHEDULE = (
    (0, "select"),
    (1, "select"),
    (0, "select"),
    (0, "noQuery"),
    (1, "noQuery"),
    (0, "slot"),
    (1, "slot"),
)


class History:
    def __init__(self, raw):
        self.raw = raw
        self.reads = []

    def fetch(self, idx, bit, arm):
        if not len(idx) or np.any((idx < 0) | (idx >= len(self.raw["states"]))):
            raise ValueError("Unknown past profile")
        if bit not in (0, 1) or arm not in ("select", "slot", "noQuery"):
            raise ValueError("Unknown comparison")
        self.reads.append(idx.copy())
        multiple = self.raw["partialmask"][idx].sum(1) > 1
        omit = multiple & (arm != "slot")
        peaks = self.raw["partialpeaks"][idx, 2 * omit.astype(int)]
        probe = 2 * table()[1::2, self.raw["partialchoice"][idx]].T - 1
        return np.column_stack([peaks, probe, np.full(len(idx), 2 * bit - 1)]), omit


def apply(net, block, model, gate, store, seq, bounds, requests, bits, bit, arm):
    trace = []

    def hook(_, args, kwargs):
        if trace:
            raise ValueError("Repeated query")
        h = _hidden(args, kwargs)
        roles, cos, allow = gate(pool(h, bounds))
        idx = torch.where(allow)[0]
        fetched = torch.full((len(seq),), -1, dtype=torch.long, device=h.device)
        omit = torch.zeros_like(allow)
        delta = torch.zeros_like(h[:, -1], dtype=torch.float32)
        scores = delta.new_zeros((len(seq), 8))
        if idx.numel():
            context, skip = store.fetch(requests[idx.cpu().numpy()], bit, arm)
            fetched[idx] = torch.as_tensor(store.reads[-1], device=h.device)
            omit[idx] = torch.as_tensor(skip, device=h.device)
            profile = torch.as_tensor(context, device=h.device, dtype=torch.float32)
            x = torch.cat([bits[idx], profile], 1)
            delta[idx] = model(h[idx, -1], x, arm).sum(1)
            scores[idx] = model.scores
        trace.append((roles, cos, allow, fetched, omit, scores))
        return _write(args, kwargs, h, delta)

    with block.register_forward_pre_hook(hook, with_kwargs=True):
        y = net(input_ids=seq, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    return y, trace[0]
