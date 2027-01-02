"""Dense full-row oracle for the two-stage directional and rule comparison."""

import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, recurrent

MODES = ("learned", "plain", "reverse", "direct", "bypass", "zero", "off")


def _unit(x):
    return F.normalize(x, dim=-1, eps=1e-12)


def _gate(h, weight, mode):
    if mode == "zero":
        return h.new_zeros(4)
    a, b = h[::2], h[1::2]
    diff = (a - b).abs()
    size = a.norm(dim=1) + b.norm(dim=1)
    ratio = 4 * diff.norm(dim=1) / size.clamp_min(1e-12)
    features = torch.cat(
        (_unit(a + b), _unit(diff), ratio[:, None], h.new_ones(4, 1)), dim=1
    )
    raw = features @ weight
    if not torch.isfinite(raw).all():
        raise ArithmeticError("Nonfinite relation")
    return torch.where(raw.abs() >= 0.25, raw.clamp(-1, 1), 0.0)


def _changes(h, orientation, pending, gate, shared, probe, theta, mode):
    """Construct the real edit, read-only branch and scalar control separately."""
    actual = torch.zeros_like(h)
    shadow = torch.zeros_like(h)
    shift = torch.zeros_like(orientation)
    direction = _unit(theta[:-1])
    for i in range(4):
        a, b = 2 * i, 2 * i + 1
        radius = 0.05 * torch.minimum(h[a].norm(), h[b].norm())
        g = gate[i]
        if g == 0:
            if mode == "off":
                continue
            gap = abs(probe[a] - probe[b])
            rule = -1.0 if shared[i] else gap / (gap + math.log(3.0))
            half = (h[a] - h[b]) * 0.5
            clipped = half * (radius / half.norm().clamp_min(1e-30)).clamp_max(1)
            if pending[a]:
                actual[a] = rule * clipped
            if pending[b]:
                actual[b] = -rule * clipped
        elif pending[a] and pending[b]:
            s = 1 if g < 0 else -1
            polarity = torch.sign(orientation[a] + s * orientation[b])
            if mode == "direct":
                shift[a] = 0.4 * g.abs() * polarity
                shift[b] = s * shift[a]
            elif mode in ("learned", "reverse", "bypass"):
                first = radius * g.abs() * polarity * direction
                target = shadow if mode == "bypass" else actual
                target[a] = -first if mode == "reverse" else first
                target[b] = s * target[a]
    if not all(torch.isfinite(x).all() for x in (actual, shadow, shift)):
        raise ArithmeticError("Nonfinite intervention")
    return actual, shadow, shift


def _validate(c, w, ids, loc, shared, weight, theta, mode, yn):
    if (
        not isinstance(mode, str)
        or mode not in MODES
        or not isinstance(c, Mapping)
        or len(c.get("layer_types", ())) != 52
        or not isinstance(w, Mapping)
        or "model.embed_tokens.weight" not in w
        or "lm_head.weight" not in w
        or any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            for t in (ids, loc, shared, weight, theta)
        )
        or ids.ndim != 2
        or len(ids) != 8
        or ids.dtype != torch.long
        or loc.shape != (8, 3)
        or loc.dtype != torch.long
        or shared.shape != (4,)
        or shared.dtype != torch.bool
        or weight.dtype not in (torch.float32, torch.float64)
        or theta.dtype != weight.dtype
        or not torch.isfinite(weight).all()
        or not torch.isfinite(theta).all()
        or any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or t.dtype != weight.dtype
            for t in w.values()
        )
    ):
        raise ValueError(
            "Expected eight isolated CPU rows, pair flags and matching heads"
        )
    embedding, head = w["model.embed_tokens.weight"], w["lm_head.weight"]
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
        raise ValueError("Invalid report offsets, coefficient dimensions or readout")


@torch.no_grad()
def forward(c, w, ids, loc, shared, weight, theta, mode, yn=(1, 2)):
    """Return decisions and original-row traces after a dense single-loop pass.

    The result is bits, exit layers, transfer flags, selected local scores,
    gates, actual edit, original shadow, scalar shift, layer-46 signal and
    pre-write layer-42 states. Only the layer-46 read sees the scaled shadow.
    """
    _validate(c, w, ids, loc, shared, weight, theta, mode, yn)
    rows = torch.arange(8, device="cpu")
    last = loc[:, 0]
    head = w["lm_head.weight"]
    readout = head[yn[0]] - head[yn[1]]
    bits = torch.zeros(8, dtype=torch.bool, device="cpu")
    exits = torch.full_like(rows, -1)
    transfer = torch.zeros_like(bits)
    used = theta.new_zeros(8)

    def decide(values, gate, layer):
        if not torch.isfinite(values).all():
            raise ArithmeticError("Nonfinite endpoint score")
        pending = exits < 0
        strong = pending & (values.abs() >= 0.25)
        for row in range(8):
            if not pending[row]:
                continue
            peer, g = row ^ 1, gate[row // 2]
            if layer == 51 or strong[row]:
                bits[row] = values[row] > 0
            elif strong[peer] and g != 0:
                bits[row] = (values[peer] > 0) ^ (g > 0)
                transfer[row] = True
            else:
                continue
            exits[row] = layer
            used[row] = values[row]

    class Dense(Dory):
        multiplier = None

        def linear(self, name, x):
            value = super().linear(name, x)
            # Capture the actual one-loop coefficients on the residual path.
            # The shadow itself never enters the backbone tensors.
            if mode == "bypass" and 42 < self.end <= 46:
                if name == "model.state_update.proj":
                    mix = F.softplus(w["model.state_update.base_alpha_raw"])
                    self.multiplier = torch.sigmoid(value[rows, last]) * mix
                elif name == "model.loop_seam.exit_gate":
                    self.multiplier = self.multiplier * (1 + value)
            return value

        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j == 42:
                h = self.h42 = out[rows, last]
                self.gate = _gate(h, weight, mode)
                first = _unit(h) @ theta[:-1] + theta[-1]
                decide(first, self.gate, 42)
                probe = (self.norm(h) * w["model.norm_f.weight"]) @ readout
                self.delta, self.shadow, self.shift = _changes(
                    h, first, exits < 0, self.gate, shared, probe, theta, mode
                )
                active = self.delta.ne(0).any(dim=1)
                out[rows[active], last[active]] += self.delta[active]
            if j == 46:
                h = out[rows, last]
                if mode == "bypass":
                    scale = self.multiplier if 42 < self.end <= 46 else 1.0
                    h = h + scale * self.shadow
                second = _unit(h) @ theta[:-1] + theta[-1] + self.shift
                self.signal = torch.where(exits < 0, second, 0.0)
                decide(self.signal, self.gate, 46)
            return out

    net = Dense(c, w, backend=recurrent)
    if not 0 <= net.start <= 42 or not net.start < net.end <= 52:
        raise ValueError("Invalid recurrent interval")
    final = net.finish(net.encode(ids), 1)
    decide(final[rows, last] @ readout + net.shift, net.gate, 51)
    return (
        bits,
        exits,
        transfer,
        used,
        net.gate,
        net.delta,
        net.shadow,
        net.shift,
        net.signal,
        net.h42,
    )
