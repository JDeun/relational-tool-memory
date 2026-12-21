"""Store three views of the same paired examples and write one shared role axis."""

import torch
from rtm_repair_casewrite_layer import _norm, _signs
from torch import nn


def keys(parts):
    if parts.ndim != 3 or parts.shape[1] != 3:
        raise ValueError("Expected separate input, result and request states")
    value, result, body = parts.double().unbind(1)
    relation = result / _norm(result) - value / _norm(value)
    combined = torch.stack((relation, result, body), dim=1)
    return combined / _norm(combined)


class DeltaMemory(nn.Module):
    """One history. Local reassignment leaves the learned write basis frozen."""

    def __init__(self, parts, state, index, receipt):
        super().__init__()
        items = keys(torch.as_tensor(parts))
        device = items.device
        if len(items) != 64 or state.shape != (64, 2, items.shape[-1]):
            raise ValueError("Expected complete history")
        order = torch.as_tensor(index, device=device, dtype=torch.long)
        limits = order.new_tensor([8, 2, 2, 2])
        if (
            order.shape != (64, 4)
            or (order < 0).any()
            or (order >= limits).any()
            or len(order.unique(dim=0)) != 64
        ):
            raise ValueError("Invalid group, language, role or variant")
        signs = _signs(receipt, device)
        s = torch.as_tensor(state, device=device).double()
        s = s / _norm(s)
        write = (s[:, 0] - s[:, 1]) * signs[:, None]
        other = torch.arange(8, device=device)[:, None] != order[:, 0]
        axis = other.double() @ write
        self.register_buffer("axis", axis / _norm(axis))
        self.register_buffer("examples", items)
        self.register_buffer("slot", order[:, 0] * 2 + order[:, 1])
        self.register_buffer("local", torch.empty_like(signs))
        for name in ("mid", "direction"):
            self.register_buffer(name, items.new_empty((16, 3, items.size(-1))))
        self.replace(signs)

    @torch.no_grad()
    def replace(self, values):
        signs = _signs(values, self.examples.device)
        group = torch.arange(16, device=signs.device)[:, None] == self.slot
        pos = group & (signs == 1)
        if (pos.sum(1) != 2).any():
            raise ValueError("Expected two observations for each role")
        weights = torch.stack([pos, group & ~pos]).double()
        means = (weights @ self.examples.flatten(1)).reshape(2, *self.mid.shape) / 2
        direction = (means[0] - means[1]) / 2
        if (_norm(direction) < 1e-12).any():
            raise ValueError("Indistinguishable centers")
        self.local.copy_(signs)
        self.mid.copy_(means.mean(0))
        self.direction.copy_(direction)

    def forward(self, parts, state, route, stage):
        if (
            stage not in range(8)
            or route.shape != (len(parts), 2)
            or route.dtype != torch.long
        ):
            raise ValueError("Use only group and language")
        if (route < 0).any() or (route >= route.new_tensor([8, 2])).any():
            raise ValueError("Route outside memory")
        g, lang = route.T
        slot = 2 * g + lang
        d = self.direction[slot]
        score = (
            ((keys(parts) - self.mid[slot]) * d).sum(-1) / d.square().sum(-1)
        ).clamp(-1, 1)
        if stage == 0:
            return state, score
        value = score[:, 2 if stage in (6, 7) else 0]
        update = 0.02 * value[:, None] * self.axis[g]
        edited = state.double() + _norm(state.double()) * torch.stack(
            (update, -update), 1
        )
        return edited.to(state.dtype), score
