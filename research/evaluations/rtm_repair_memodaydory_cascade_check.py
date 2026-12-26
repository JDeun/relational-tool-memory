"""Dense, full-sequence CPU oracle for two endpoint decisions and a final read."""

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_recall_model import _adjust, _write, features

MODES = ("learned", "direct", "plain", "reverse", "zero")


def _decide(first, second, final, gate, direct):
    """Resolve the two early decisions from independent stage snapshots."""
    pending = torch.ones(8, dtype=torch.bool, device="cpu")
    bits = torch.zeros_like(pending)
    transferred = torch.zeros_like(pending)
    exits = torch.full((8,), 51, dtype=torch.long, device="cpu")
    selected = torch.empty_like(first)
    for layer, local in ((42, first), (46, second), (51, final)):
        if direct and layer != 42:
            # A lone pending row cannot use an already retired peer.
            complete = pending.reshape(4, 2).all(dim=1)
            local = _adjust(local, torch.where(complete, gate, 0.0))
        strong = pending & (local.abs() >= 0.25)
        for row in range(8):
            if not pending[row]:
                continue
            peer = row ^ 1
            relation = gate[row // 2]
            if layer == 51 or strong[row]:
                bits[row] = local[row] > 0
            elif strong[peer] and relation != 0:
                bits[row] = (local[peer] > 0) ^ (relation > 0)
                transferred[row] = True
            else:
                continue
            selected[row] = local[row]
            exits[row] = layer
            pending[row] = False
    return bits, exits, transferred, selected


@torch.no_grad()
def forward(cfg, weights, ids, loc, weight, theta, mode, yn=(1, 2)):
    """Return bits, exit layers, transfers, own selected scores, gates and writes.

    All eight rows execute all layers once. The reverse path negates the
    internal edit only. Plain retains transfer without either intervention.
    """
    if (
        not isinstance(mode, str)
        or mode not in MODES
        or not isinstance(cfg, Mapping)
        or len(cfg.get("layer_types", ())) != 52
        or not isinstance(weights, Mapping)
        or "model.embed_tokens.weight" not in weights
        or "lm_head.weight" not in weights
        or any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            for t in (ids, loc, weight, theta)
        )
        or ids.ndim != 2
        or len(ids) != 8
        or ids.dtype != torch.long
        or loc.shape != (8, 3)
        or loc.dtype != torch.long
        or weight.dtype not in (torch.float32, torch.float64)
        or theta.dtype != weight.dtype
        or not torch.isfinite(weight).all()
        or not torch.isfinite(theta).all()
        or any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or t.dtype != weight.dtype
            for t in weights.values()
        )
    ):
        raise ValueError(
            "Expected a CPU cascade with eight sequences and matching finite coefficients"
        )
    embedding, head = weights["model.embed_tokens.weight"], weights["lm_head.weight"]
    last, report, other = loc.unbind(1)
    if (
        embedding.ndim != 2
        or head.ndim != 2
        or head.shape[1] != embedding.shape[1]
        or weight.shape != (2 * embedding.shape[1] + 2,)
        or theta.shape != (embedding.shape[1] + 1,)
        or not isinstance(yn, (tuple, list))
        or len(yn) != 2
        or any(type(i) is not int or not 0 <= i < len(head) for i in yn)
        or yn[0] == yn[1]
        or (ids < 0).any()
        or (ids >= len(embedding)).any()
        or (report != other).any()
        or (report < 0).any()
        or (report >= last).any()
        or (last >= ids.size(1)).any()
        or ids[torch.arange(ids.size(1), device="cpu") > last[:, None]].any()
    ):
        raise ValueError("Invalid isolated reports, readout or coefficient dimensions")
    rows = torch.arange(8, device="cpu")

    class Dense(Dory):
        first = second = None

        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j not in (42, 46):
                return out
            endpoints = out[rows, last]
            orientation = (
                F.normalize(endpoints, dim=-1, eps=1e-12) @ theta[:-1] + theta[-1]
            )
            if not torch.isfinite(orientation).all():
                raise ArithmeticError("Invalid orientation")
            if j == 42:
                self.first = orientation
                raw = features(endpoints) @ (
                    torch.zeros_like(weight) if mode == "zero" else weight
                )
                if not torch.isfinite(raw).all():
                    raise ArithmeticError("Invalid relation")
                self.gate = torch.where(raw.abs() >= 0.25, raw.clamp(-1, 1), 0.0)
                self.delta = torch.zeros_like(endpoints)
                if mode in ("learned", "reverse"):
                    signed = -self.gate if mode == "reverse" else self.gate
                    self.delta = _write(endpoints, signed)
                    active = signed.repeat_interleave(2) != 0
                    if active.any():
                        out[rows[active], last[active]] += self.delta[active]
            else:
                self.second = orientation
            return out

    net = Dense(cfg, weights, backend=recurrent)
    if not 0 <= net.start <= 42 or not net.start < net.end <= 52:
        raise ValueError("Invalid recurrent interval")
    z = net.finish(net.encode(ids), 1)
    final = z[rows, last] @ (head[yn[0]] - head[yn[1]])
    if net.first is None or net.second is None or not torch.isfinite(final).all():
        raise ArithmeticError("Missing or invalid cascade readout")
    decisions = _decide(net.first, net.second, final, net.gate, mode == "direct")
    return *decisions, net.gate, net.delta
