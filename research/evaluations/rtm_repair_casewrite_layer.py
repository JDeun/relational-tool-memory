"""Paired memory writes from signed historical examples and a held-out axis."""

import torch
from torch import nn


def _norm(x):
    length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    if not (torch.isfinite(length) & (length > 0)).all():
        raise ValueError("Expected finite nonzero vectors")
    return length


def _signs(values, device):
    signs = torch.as_tensor(values, device=device)
    if signs.shape != (64,) or not ((signs == 1) | (signs == -1)).all():
        raise ValueError("Expected one signed response per example")
    return signs.detach().to(dtype=torch.int8, copy=True)


class CaseMemory(nn.Module):
    """Keep support examples and refreshable local mappings outside model weights."""

    def __init__(self, history_key, history_state, history_index, signs):
        super().__init__()
        keys = torch.as_tensor(history_key, dtype=torch.float32).detach().double()
        states = (
            torch.as_tensor(history_state, device=keys.device, dtype=torch.float32)
            .detach()
            .double()
        )
        index = torch.as_tensor(history_index, device=keys.device)
        if (
            keys.ndim != 2
            or keys.shape[0] != 64
            or keys.shape[1] == 0
            or states.shape != (64, 2, keys.shape[1])
        ):
            raise ValueError("Expected 64 keys and two display states per key")
        if index.shape != (64, 4) or index.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError("Invalid historical index")
        index = index.to(dtype=torch.long, copy=True)
        sizes = index.new_tensor([8, 2, 2, 2])
        if (
            (index < 0).any()
            or (index >= sizes).any()
            or index.unique(dim=0).shape[0] != 64
        ):
            raise ValueError("Missing or repeated historical example")
        labels = _signs(signs, keys.device)
        self.register_buffer("keys", keys / _norm(keys))
        self.register_buffer("states", states / _norm(states))
        self.register_buffer("index", index)
        self.register_buffer("clean_signs", labels)
        self.register_buffer("local_signs", torch.empty_like(labels))

        # A local correction cannot redefine the cross-group write direction.
        other = torch.arange(8, device=keys.device)[:, None] != index[:, 0]
        contrasts = (self.states[:, 0] - self.states[:, 1]) * labels[:, None]
        direction = other.double() @ contrasts / other.sum(1, keepdim=True)
        size = _norm(direction)
        if (size < 1e-12).any():
            raise ValueError("Indistinguishable cross-group display states")
        self.register_buffer("axis", direction / size)
        shape = (8, 2, keys.shape[1])
        self.register_buffer("center", keys.new_empty(shape))
        self.register_buffer("direction", keys.new_empty(shape))
        self.replace(labels)

    @torch.no_grad()
    def replace(self, local_signs):
        """Commit only complete, nondegenerate local prototypes."""
        labels = _signs(local_signs, self.keys.device)
        slot = 2 * self.index[:, 0] + self.index[:, 1]
        local = torch.arange(16, device=self.keys.device)[:, None] == slot
        weights = torch.stack((local & (labels == 1), local & (labels == -1)))
        counts = weights.sum(-1, keepdim=True)
        if (counts == 0).any():
            raise ValueError("Missing response polarity in a language and group")
        means = (weights.double() @ self.keys / counts).reshape(2, 8, 2, -1)
        delta = (means[0] - means[1]) / 2
        if (_norm(delta) < 1e-12).any():
            raise ValueError("Indistinguishable prototypes")
        self.center.copy_((means[0] + means[1]) / 2)
        self.direction.copy_(delta)
        self.local_signs.copy_(labels)

    def forward(self, key, state, groups, languages, mode):
        if mode not in ("blank", "exchange", "write"):
            raise ValueError("Invalid case memory mode")
        if (
            key.ndim != 2
            or key.shape[1] != self.keys.shape[1]
            or state.shape != (len(key), 2, key.shape[1])
            or not key.is_floating_point()
            or not state.is_floating_point()
            or any(
                x.device != self.keys.device for x in (key, state, groups, languages)
            )
        ):
            raise ValueError("Invalid query key or paired states")
        for ids, limit in ((groups, 8), (languages, 2)):
            if (
                ids.dtype != torch.long
                or ids.shape != (len(key),)
                or ((ids < 0) | (ids >= limit)).any()
            ):
                raise ValueError("Invalid group or language")
        x = key.double()
        residual = state.double()
        length = _norm(residual)
        offset = x / _norm(x) - self.center[groups, languages]
        d = self.direction[groups, languages]
        score = ((offset * d).sum(-1) / d.square().sum(-1)).clamp(-1, 1)
        if mode == "blank":
            return state, score
        if mode == "exchange":
            return state.flip(1), score
        write = (0.02 * score[:, None]) * self.axis[groups]
        current = residual + length * torch.stack([write, -write], dim=1)
        return current.to(state.dtype), score
