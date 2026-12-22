"""Direct readouts of signed observation features and two audited error rates."""

from numbers import Integral

import numpy as np
import torch
from torch import nn

_FEATURES = 3 * 19 * 3


def _array(value, label):
    x = np.asarray(value)
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError(f"Expected finite real {label}")
    return x.astype(np.float64, copy=False)


def design(key, trust):
    """Stack raw features and their interactions with both signed reliabilities."""
    key = _array(key, "observations")
    trust = _array(trust, "error rates")
    if key.ndim != 3 or key.shape[1:] != (3, 19) or not len(key):
        raise ValueError("Expected a nonempty batch of three 19-feature observations")
    if trust.shape != (len(key), 2) or np.any((trust < 0) | (trust > 1)):
        raise ValueError("Expected two error rates in [0, 1] per example")
    flat = key.reshape(len(key), -1)
    e, f = 1 - 2 * trust.T
    return np.concatenate((flat, flat * e[:, None], flat * f[:, None]), axis=1)


def ridge(key, trust, mass):
    """Fit a unit-penalty model with positive margins favoring the first label."""
    x = design(key, trust)
    mass = _array(mass, "target masses")
    if mass.shape != (len(x), 2) or (mass < 0).any():
        raise ValueError("Expected two nonnegative target masses per example")
    total = mass.sum(1)
    if not np.isclose(total.sum(), len(x) / 4, rtol=1e-7, atol=0):
        raise ValueError("Expected total target mass N/4")
    # Zero-mass examples have no target and contribute nothing to the fit.
    keep = total > 0
    weight = np.sqrt(4 * total[keep])
    target = (mass[keep, 0] - mass[keep, 1]) / total[keep]
    # Append the identity penalty without forming the normal equations.
    lhs = np.vstack((x[keep] * weight[:, None], np.eye(_FEATURES)))
    rhs = np.concatenate((target * weight, np.zeros(_FEATURES)))
    return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


def predict(key, trust, coef):
    coef = _array(coef, "coefficients")
    if coef.shape != (_FEATURES,):
        raise ValueError("Expected one coefficient per design column")
    return design(key, trust) @ coef


def _tensor(x, label):
    if (
        not torch.is_tensor(x)
        or not x.is_floating_point()
        or not torch.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite floating-point {label}")


class _Head(nn.Module):
    def __init__(self, width, budget, use_state):
        super().__init__()
        if any(
            isinstance(v, bool) or not isinstance(v, Integral) or v <= 0
            for v in (width, budget)
        ):
            raise ValueError("Expected positive integer width and budget")
        self.width = int(width)
        self.rank = int(budget) // (_FEATURES + 1 + (self.width if use_state else 0))
        if self.rank == 0:
            raise ValueError("Insufficient budget for a single hidden unit")
        self.encode = nn.Linear(_FEATURES, self.rank, bias=False)
        self.activation = nn.Tanh()
        self.output = nn.Linear(self.rank, 1, bias=False)

    def _code(self, key, trust):
        _tensor(key, "observations")
        _tensor(trust, "error rates")
        if key.ndim != 3 or key.shape[1:] != (3, 19) or not len(key):
            raise ValueError(
                "Expected a nonempty batch of three 19-feature observations"
            )
        if trust.shape != (len(key), 2) or ((trust < 0) | (trust > 1)).any():
            raise ValueError("Expected two error rates in [0, 1] per example")
        flat = key.flatten(1).to(self.encode.weight.dtype)
        e, f = (1 - 2 * trust.to(flat.dtype)).split(1, dim=1)
        return self.activation(
            self.encode(torch.cat((flat, flat * e, flat * f), dim=1))
        )

    def _logits(self, code):
        score = self.output(code)
        return torch.cat((score, -score), dim=1)


class Wide(_Head):
    """Spend the full hidden-unit budget on direct observation features."""

    def __init__(self, width, budget):
        super().__init__(width, budget, use_state=False)

    def forward(self, key, trust):
        return self._logits(self._code(key, trust))


class StateWide(_Head):
    """Modulate each direct hidden unit with the normalized pre-MLP state."""

    def __init__(self, width, budget):
        super().__init__(width, budget, use_state=True)
        self.condition = nn.Linear(self.width, self.rank, bias=False)

    def forward(self, key, trust, h):
        code = self._code(key, trust)
        _tensor(h, "hidden states")
        if h.shape != (len(code), self.width):
            raise ValueError("Expected one aligned pre-MLP state per example")
        if h.dtype in (torch.float16, torch.bfloat16):
            h = h.float()
        rms = h.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        gate = self.condition((h / rms).to(self.condition.weight.dtype))
        return self._logits(code * (1 + 0.25 * torch.tanh(gate)))
