"""Rank the next tool with either internal, absent, or late relation evidence."""

import numpy as np
import torch
from torch import nn

_ALPHA = {"normal": 1.0, "erase": 0.0, "reverse": -1.0}
_MASKED = -1e6


class _Ranker(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ("inside", "removed", "late"):
            raise ValueError("unknown relation mode")
        self.mode = mode
        # Allocate in a fixed order even when a path is unused. Inactive
        # parameters have no gradient and are never read to compute the score.
        opts = {"device": "cpu", "dtype": torch.float64}
        self.own = nn.Linear(24, 16, **opts)
        self.relation = nn.Linear(8, 16, **opts)
        self.read = nn.Linear(16, 1, **opts)
        self.late = nn.Linear(8, 1, bias=False, **opts)

    def forward(self, x, z, alpha):
        hidden = self.own(x)
        if self.mode == "inside" and alpha:
            hidden = hidden + alpha * self.relation(z).tanh()
        score = self.read(hidden.tanh())
        if self.mode == "late" and alpha:
            score = score + alpha * self.late(z)
        return score.squeeze(-1)


def _arrays(own, relations, valid):
    mask = np.asarray(valid)
    if mask.ndim != 2 or mask.shape[1] != 6 or mask.dtype.kind != "b":
        raise ValueError("expected a boolean mask with six columns")
    if not len(mask) or not mask.any(axis=1).all():
        raise ValueError("expected at least one valid candidate per row")

    def clean(values, width):
        a = np.asarray(values, dtype=np.float64)
        if a.shape != (*mask.shape, width) or not np.isfinite(a[mask]).all():
            raise ValueError("invalid candidate features")
        # Keep padded values out of both the score and the weight gradients.
        return np.where(mask[..., None], a, 0.0)

    return clean(own, 24), clean(relations, 8), mask


def _tensors(own, relations, valid):
    return tuple(torch.tensor(a, device="cpu") for a in _arrays(own, relations, valid))


def fit(own, relations, valid, targets, seed, mode):
    """Fit exactly 120 full-batch updates and return the terminal model."""
    x, z, mask = _tensors(own, relations, valid)
    labels = np.asarray(targets)
    n = len(mask)
    if labels.shape != (n,) or labels.dtype.kind not in "iu":
        raise ValueError("expected one integer target per row")
    if (labels < 0).any() or (labels >= 6).any():
        raise ValueError("target outside candidate axis")
    y = torch.tensor(labels.astype(np.int64), device="cpu")
    if not mask.gather(1, y[:, None]).all():
        raise ValueError("target is a masked candidate")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed))
        model = _Ranker(mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.01)
    losses = []
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, z, 1.0).masked_fill(~mask, -torch.inf)
        loss = nn.functional.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise ArithmeticError("non-finite training loss")
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    return model.eval().requires_grad_(False), losses


@torch.no_grad()
def predict(model, own, relations, valid, ablation="normal"):
    """Intervene on the relation path only, without updating coefficients."""
    if ablation not in _ALPHA:
        raise ValueError("unknown ablation")
    x, z, mask = _tensors(own, relations, valid)
    scores = model(x, z, _ALPHA[ablation]).masked_fill(~mask, _MASKED)
    return scores.numpy()


def parameters(model):
    """Return the mode and named PyTorch weights, in output-by-input order."""
    return {
        "mode": model.mode,
        "state_dict": {name: t.tolist() for name, t in model.state_dict().items()},
    }


def reference(model, own, relations, valid):
    """Independently expand the normal forward equations in NumPy."""
    x, z, mask = _arrays(own, relations, valid)
    weights = {k: v.numpy() for k, v in model.state_dict().items()}
    u = x @ weights["own.weight"].T + weights["own.bias"]
    if model.mode == "inside":
        r = np.tanh(z @ weights["relation.weight"].T + weights["relation.bias"])
        u = u + r
    scores = np.tanh(u) @ weights["read.weight"][0] + weights["read.bias"][0]
    if model.mode == "late":
        scores = scores + z @ weights["late.weight"][0]
    return np.where(mask, scores, _MASKED)
