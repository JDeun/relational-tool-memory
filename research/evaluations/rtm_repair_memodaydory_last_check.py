"""Independent full-sequence oracle for a paired edit after Dory layer 42."""

from collections.abc import Mapping

import torch
from rtm_repair_memodaydory_model import Dory, recurrent


def _edit(hidden, gate):
    """Compute once per pair and form the other row by exact negation."""
    delta = torch.zeros_like(hidden)
    for i, coefficient in enumerate(gate):
        if coefficient == 0:
            continue
        a, b = hidden[2 * i], hidden[2 * i + 1]
        half = (a - b) / 2
        radii = torch.stack([torch.linalg.vector_norm(v) for v in (a, b, half)])
        if not torch.isfinite(radii).all():
            raise ArithmeticError("Nonfinite edit magnitude")
        budget = 0.05 * radii[:2].min()
        scale = (budget / radii[2].clamp_min(1e-30)).clamp_max(1)
        moved = coefficient * (half * scale)
        delta[2 * i] = moved
        delta[2 * i + 1] = -moved
    return delta


@torch.no_grad()
def reference(cfg, weights, ids, last, gate, yn=(1, 2)):
    """Run one full CPU loop and return h42, edit, normalized endpoints and margins."""
    if (
        not isinstance(cfg, Mapping)
        or len(cfg.get("layer_types", ())) != 52
        or not isinstance(weights, Mapping)
        or "model.embed_tokens.weight" not in weights
        or "lm_head.weight" not in weights
        or any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            for t in (ids, last, gate)
        )
        or ids.dtype != torch.long
        or ids.ndim != 2
        or not ids.numel()
        or len(ids) % 2
        or last.dtype != torch.long
        or last.shape != (len(ids),)
        or (last < 0).any()
        or (last >= ids.shape[1]).any()
        or gate.dtype not in (torch.float32, torch.float64)
        or gate.shape != (len(ids) // 2,)
        or not torch.isfinite(gate).all()
        or (gate.abs() > 1).any()
        or any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or t.dtype != gate.dtype
            for t in weights.values()
        )
    ):
        raise ValueError(
            "Expected 52 layers, adjacent CPU sequences, endpoints and finite signed gates"
        )
    embedding, head = weights["model.embed_tokens.weight"], weights["lm_head.weight"]
    if (
        embedding.ndim != 2
        or head.ndim != 2
        or embedding.shape[1] != head.shape[1]
        or (ids < 0).any()
        or (ids >= len(embedding)).any()
        or not isinstance(yn, (list, tuple))
        or len(yn) != 2
        or any(type(i) is not int or not 0 <= i < len(head) for i in yn)
        or yn[0] == yn[1]
    ):
        raise ValueError("Invalid tokens or Yes/No readout")
    rows = torch.arange(len(ids), device="cpu")

    class Full(Dory):
        h42 = None
        delta = None

        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j == 42:
                if self.h42 is not None:
                    raise RuntimeError("Repeated layer-42 read")
                self.h42 = out[rows, last]
                if not torch.isfinite(self.h42).all():
                    raise ArithmeticError("Nonfinite layer-42 endpoints")
                self.delta = _edit(self.h42, gate)
                active = self.delta.ne(0).any(dim=1)
                if active.any():
                    out[rows[active], last[active]] += self.delta[active]
            return out

    # The layer hook precedes Dory's recurrent exit when end > 42 and
    # follows it otherwise. Every token takes part in the normal forward.
    net = Full(cfg, weights, backend=recurrent)
    if not 0 <= net.start < net.end <= 52:
        raise ValueError("Invalid recurrent interval")
    final = net.finish(net.encode(ids), 1)[rows, last]
    if net.h42 is None:
        raise RuntimeError("Missing layer-42 read")
    margins = final @ (head[yn[0]] - head[yn[1]])
    if not torch.isfinite(final).all() or not torch.isfinite(margins).all():
        raise ArithmeticError("Nonfinite Dory readout")
    return net.h42, net.delta, final, margins
