"""Content keys at the two candidate slots, orthogonal to the evidence plane."""

import numpy as np
import torch
from rtm_repair_canary_layer import Evidence

STRENGTH = 0.08
MODES = ("full", "swap", "noKey", "keyOnly", "blank")


def displayed(pair):
    """Flatten canonical and reversed candidate assignments in prompt order."""
    if (
        pair.shape != (64, 2)
        or pair.dtype.kind not in "iu"
        or not np.isin(pair, np.arange(8)).all()
        or (pair[:, 0] == pair[:, 1]).any()
    ):
        raise ValueError("Invalid archived pair")
    return np.stack((pair, pair[:, ::-1]), axis=1).reshape(128, 2)


def project(means, axes):
    """Use the unweighted archive mean, never the frequency in the prompts."""
    if means.ndim != 2 or means.shape[0] != 8 or axes.shape != (2, means.shape[1]):
        raise ValueError("Expected eight archives and two evidence axes")
    x = means.double()
    a = axes.double()
    x = x - x.mean(0)
    residual = x - (x @ a.T) @ a
    norm = residual.norm(dim=-1, keepdim=True)
    if (
        not torch.isfinite(norm).all()
        or not (norm > 1e-6 * x.norm(dim=-1, keepdim=True)).all()
    ):
        raise ValueError("Degenerate archive key")
    return (residual / norm).float()


class KeyMemory(Evidence):
    def __init__(self, unit, means):
        super().__init__(unit)
        self.register_buffer("keys", project(means, self.axes))
        self.register_buffer("binding", torch.empty((0, 2), dtype=torch.long))

    def bind(self, ids):
        idx = torch.as_tensor(ids, device=self.keys.device)
        if (
            idx.shape != (len(self.record), 2)
            or idx.is_floating_point()
            or idx.dtype == torch.bool
            or not ((idx >= 0) & (idx < len(self.keys))).all()
            or (idx[:, 0] == idx[:, 1]).any()
        ):
            raise ValueError("Invalid slot assignment")
        self.binding = idx.long().clone()

    def forward(self, idx, adapter, mode):
        if mode not in MODES or len(self.binding) != len(self.record):
            raise ValueError("Unknown mode or missing key assignment")
        _, deltas = super().forward(idx, adapter)
        if mode in ("keyOnly", "blank"):
            deltas.zero_()
        if mode in ("full", "swap", "keyOnly"):
            ids = self.binding[idx]
            if mode == "swap":
                ids = ids.flip(1)
            deltas[:, :2] += STRENGTH * self.keys[ids]
        return deltas

    def bounds(self, mode, adapter):
        status = 0.0 if mode in ("keyOnly", "blank") else adapter.unit[1].norm().item()
        key = STRENGTH if mode in ("full", "swap", "keyOnly") else 0.0
        return np.hypot(status, key), STRENGTH if status else 0.0
