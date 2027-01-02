"""Compact per-policy score offsets applied before the final readout block."""

import numpy as np
import torch
from rtm_repair_memodaythin_layer import depth
from rtm_repair_replica_general import GENERAL
from torch import nn


class Offset(nn.Module):
    """Store 64 gated scalars and one residual direction per language."""

    def __init__(self, head, scores):
        super().__init__()
        if scores.shape != (64, 2, 2) or scores.dtype != torch.float32:
            raise ValueError("Expected float32 scores for 64 pairs at two depths")
        w = head.coef.detach()
        if w.ndim != 2 or w.shape[0] != 2 or not w.shape[1]:
            raise ValueError("Expected two nonempty language directions")
        for tensor in (head.mean, head.scale, w):
            if (
                tensor.shape != w.shape
                or tensor.device != scores.device
                or tensor.dtype != torch.float32
            ):
                raise ValueError("Expected a matching bilingual float32 reader")

        refs = scores.detach()
        gate = (refs[..., 0] > refs[..., 1]).all(dim=1)
        shift = torch.where(gate, -0.5 * refs[:, 1].mean(dim=1), 0.0)
        unit = head.scale.detach() * w / ((w * w).sum(dim=1, keepdim=True) + 1e-12)
        self.register_buffer("gate", gate, persistent=False)
        self.register_buffer("shift", shift, persistent=False)
        self.register_buffer("unit", unit, persistent=False)

    def forward(self, x, i):
        if (
            x.shape != self.unit.shape[1:]
            or x.device != self.unit.device
            or not x.is_floating_point()
        ):
            raise ValueError("Expected a last-token vector on the reader device")
        if (
            not isinstance(i, (int, np.integer))
            or isinstance(i, bool)
            or not 0 <= i < 64
        ):
            raise ValueError("Invalid policy address")
        slot = int(i)
        return (x.float() + self.shift[slot] * self.unit[slot % 2]).to(x.dtype)


def _edited(net, block, ids, axis, slot):
    called = False

    def edit(module, args, kwargs):
        nonlocal called
        h = args[0] if args else kwargs["hidden_states"]
        if called or h.ndim != 3 or h.shape[0] != 1 or not h.shape[1]:
            raise ValueError("Expected just one residual stream")
        called = True
        out = h.clone()
        out[0, -1] = axis(h[0, -1], slot)
        if args:
            return (out, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    with block.register_forward_pre_hook(edit, with_kwargs=True):
        result = net(input_ids=ids, use_cache=False, logits_to_keep=1)
    if not called:
        raise ValueError("Final readout block was skipped")
    return result.logits[0, -1]


@torch.no_grad()
def general(net, tok, axis, device):
    """Check disabled drift and full-vocabulary changes using the stored gates."""
    block = net.model.language_model.layers[depth(net)[2] - 1]
    rows = []
    for j, (question, _, _) in enumerate(GENERAL):
        tokens = tok(question, add_special_tokens=True).input_ids
        ids = torch.tensor([tokens], device=device)
        before = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        slot = 2 * (j % 12) + int(j < 12)
        edited = _edited(net, block, ids, axis, slot)
        after = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        a, b = before.double().log_softmax(-1), edited.double().log_softmax(-1)
        drift = (before.double() - after.double()).abs().max()
        kl = (a.exp() * (a - b)).sum()
        rows.append(torch.stack((drift, kl, a.argmax(), b.argmax())))
    result = torch.stack(rows).cpu().numpy()
    if (
        result.shape != (24, 4)
        or not np.isfinite(result).all()
        or np.any(result[:, 1] < -1e-10)
    ):
        raise ValueError("Invalid general question diagnostics")
    result[:, 1] = np.maximum(result[:, 1], 0)
    return result
