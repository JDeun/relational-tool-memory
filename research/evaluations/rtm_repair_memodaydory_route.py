"""Use the model's own last query to redistribute evidence between two reports."""

from math import sqrt

import rtm_repair_memodaydory_core as core
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_compact import Compact

POLICIES = ("target", "other", "balanced", "unchanged")


def redistribute(q, k, v, spans, last, policy):
    """Return the head output increment and original span masses for one query.

    Avoid a second full attention pass and never expand grouped keys or values.
    The caller supplies inclusive spans in selected / alternative order.
    """
    if policy not in POLICIES or q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("Unknown policy or invalid QKV tensors")
    b, h, t, d = q.shape
    g = k.size(1)
    if (
        min(b, h, t, d, g) <= 0
        or h % g
        or k.shape != (b, g, t, d)
        or q.dtype not in (torch.float32, torch.float64)
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or any(x.device != q.device for x in (k, v, spans, last))
    ):
        raise ValueError("Inconsistent head geometry")
    if (
        spans.shape != (b, 2, 2)
        or last.shape != (b,)
        or spans.dtype != torch.long
        or last.dtype != torch.long
    ):
        raise ValueError("Expected inclusive spans and valid end positions")
    left, right = spans.unbind(-1)
    apart = (right[:, 0] < left[:, 1]) | (right[:, 1] < left[:, 0])
    if (
        not apart.all()
        or (left < 0).any()
        or (left > right).any()
        or (right >= last[:, None]).any()
        or (last >= t).any()
    ):
        raise ValueError("Expected disjoint spans before the answer")
    pos = torch.arange(t, device=q.device)
    batch = torch.arange(b, device=q.device)
    query = q[batch, :, last].reshape(b, g, h // g, d)
    logits = (query @ k.transpose(-1, -2)) / sqrt(d)
    logits = logits.masked_fill(pos > last[:, None, None, None], -torch.inf)
    p = logits.softmax(dim=-1)
    masses = []
    values = []
    for j in (0, 1):
        mask = (pos >= left[:, j, None]) & (pos <= right[:, j, None])
        mask = mask[:, None, None, :]
        masses.append((p * mask).sum(-1))
        local = logits.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        values.append(local @ v)
    w0, w1 = masses
    moved = {
        "target": w1,
        "other": -w0,
        "balanced": (w1 - w0) / 2,
        "unchanged": torch.zeros_like(w0),
    }[policy]
    delta = (values[0] - values[1]) * moved[..., None]
    mass = torch.stack(masses, -1)
    if not torch.isfinite(delta).all() or not torch.isfinite(mass).all():
        raise ValueError("Nonfinite attention change")
    return delta.reshape(b, h, d), mass.reshape(b, h, 2)


class Routed(Compact):
    """One write per paired prefill. Keep the original model and its prefix intact."""

    _routing = None
    _bank = None
    _proof = None
    _tail = None

    def linear(self, name, x):
        y = super().linear(name, x)
        if self._bank is not None:
            tag = name.rsplit(".", 1)[-1]
            if tag in ("q_proj", "k_proj", "v_proj", "gate_head"):
                if tag in self._bank:
                    raise RuntimeError("Duplicate layer projection")
                self._bank[tag] = y
        return y

    def layer(self, x, j, cond=None):
        if self._routing is None:
            return super().layer(x, j, cond)
        layer, spans, policy, direct = self._routing
        if j == layer:
            if self._proof is not None or self._bank is not None:
                raise RuntimeError("Attempted a second intervention")
            self._bank = {}
        out = super().layer(x, j, cond)
        if j != layer and (not direct or j + 1 != len(self.c["layer_types"])):
            return out
        i, last, _, _ = core.positions(self._marks)
        if j == layer:
            bank, self._bank = self._bank, None
            b, t, _ = out.shape
            q, k, v = [
                bank[tag + "_proj"]
                .reshape(b, t, -1, self.c["head_dim"])
                .transpose(1, 2)
                for tag in "qkv"
            ]
            change, mass = redistribute(q, k, v, spans, last, policy)
            weight = self.w[f"model.layers.{j}.mixer.o_proj.weight"]
            shift = F.linear(change.flatten(1), weight)
            if cond is not None:
                shift = shift * (1 + bank["gate_head"])
            cap = 0.05 * out[i, last].norm(dim=-1, keepdim=True)
            length = shift.norm(dim=-1, keepdim=True)
            delta = shift * (cap / length.clamp_min(1e-30)).clamp(max=1)
            self._proof = (mass, delta, cap, length)
            if not direct:
                out[i, last] += delta
        if direct and j + 1 == len(self.c["layer_types"]):
            self._tail = out[i, last]
        return out

    @torch.no_grad()
    def route(self, tokens, marks, spans, layer, policy, direct=False):
        if self._routing is not None:
            raise RuntimeError("Reentrant report read")
        if (
            type(layer) is not int
            or not 0 <= layer < len(self.c["layer_types"])
            or self.c["layer_types"][layer] != "full_attention"
            or type(direct) is not bool
            or policy not in POLICIES
        ):
            raise ValueError("Need one attention layer and one routing policy")
        try:
            ids = self.prepare(tokens, marks)
            if (
                spans.shape != (len(ids), 2, 2)
                or spans.dtype != torch.long
                or not torch.equal(spans[:, :, 1], marks[:, 1:])
                or not torch.equal(spans[::2], spans[1::2].flip(1))
                or (spans[:, :, 1] >= self.prefix.repeat_interleave(2)[:, None]).any()
            ):
                raise ValueError("Inconsistent paired report positions")
            self._routing = (layer, spans, policy, direct)
            loc = core.positions(marks)
            x = self.encode(ids)

            def capture_before_norm(tail):
                self._tail = tail[loc[:2]]
                return tail

            no_suffix = self.end == len(self.c["layer_types"])
            z = self.finish(
                x, 1, after=capture_before_norm if direct and no_suffix else None
            )
            if self._proof is None:
                raise RuntimeError("Missed the requested layer")
            mass, delta, cap, length = self._proof
            if direct:
                # This readout uses only the unmodified model tail and the
                # identical gated vector. There is no new transformer layer.
                if self._tail is None:
                    raise RuntimeError("Missing unedited tail")
                a, b = core.YN
                w = self.w["lm_head.weight"]
                final = self.norm(self._tail + delta) * self.w["model.norm_f.weight"]
                scores = final @ (w[a] - w[b])
            else:
                scores = core.margin(self, z, loc)
            if not torch.isfinite(scores).all() or not torch.isfinite(delta).all():
                raise ArithmeticError("Invalid intervention")
            ratio = delta.norm(dim=-1, keepdim=True) / cap.clamp_min(1e-30)
            if (ratio > 1.00001).any():
                raise ArithmeticError("Exceeded residual budget")
            diag = torch.cat((mass.mean(1), cap, length, ratio), 1)
            return scores, mass, delta, diag
        finally:
            self._bank = self._routing = self._proof = self._tail = None
            self._clear()
