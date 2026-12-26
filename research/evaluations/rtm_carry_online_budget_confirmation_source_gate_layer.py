"""A learned duration gate between two frozen CI adapter reads."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_live as live
import torch
from torch.nn import functional as F


def _check(value, shape):
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.float64
        or value.device.type != "cpu"
        or not value.numel()
        or value.ndim != len(shape)
        or any(
            s is not None and s != v for s, v in zip(shape, value.shape, strict=True)
        )
        or not torch.isfinite(value).all()
    ):
        raise ValueError(f"Expected a finite CPU float64 tensor of shape {shape}")


def _unit(value, n):
    _check(value, (n,))
    if ((value < 0) | (value > 1)).any():
        raise ValueError("Expected probabilities in [0,1]")


def _frozen(params):
    if len(params) != 3:
        raise ValueError("Expected encoder, classifier weights and bias")
    for p, shape in zip(params, ((2, 9, 8), (32, 3), (3,)), strict=True):
        _check(p, shape)
    return tuple(p.detach() for p in params)


def write_pair(x, params):
    """Keep the four ages and request context when masking the durations."""
    _check(x, (None, 2, 8))
    if (x.abs() > 1).any():
        raise ValueError("Expected scaled CI inputs in [-1,1]")
    params = _frozen(params)
    masked = x.clone()
    masked[:, 0, :4] = 0
    full = live.write(x, params)
    blank = live.write(masked, params)
    torch.testing.assert_close(full[..., 1], blank[..., 1], rtol=0, atol=0)
    return full, blank


def blend(full, blank, g):
    """Interpolate the experience write without changing the request channel."""
    _check(full, (None, 8, 2))
    _check(blank, full.shape)
    _unit(g, len(full))
    past = torch.lerp(blank[..., 0], full[..., 0], g[:, None])
    return torch.stack((past, full[..., 1]), dim=-1)


def _features(reader, z, kind):
    _check(z, (None, 8, 2))
    if kind not in live.METHODS:
        raise ValueError("Unknown gate reader")
    h = live.prior.features(reader, z, kind)
    _check(h, (len(z), 16))
    return h


def gate_input(reader, full, kind):
    """Use the raw paired writes and the first read in classifier order."""
    h = _features(reader, full, kind)
    return torch.cat((full.flatten(1) / 0.1, h), dim=1)


def read(reader, z, kind, params):
    """Keep the second read differentiable with respect to its input write."""
    h = _features(reader, z, kind)
    logits = live.prior.logit(z, h, _frozen(params))
    _check(logits, (len(z), 3))
    return logits


def _logits(features, weights):
    return features @ weights[:-1] + weights[-1]


def gate(features, weights):
    _check(features, (None, 32))
    _check(weights, (33,))
    return _logits(features, weights).sigmoid()


@torch.inference_mode(False)
@torch.enable_grad()
def fit(features, target, batch):
    """Fit only the 32 input coefficients and one intercept on fixed draws."""
    _check(features, (None, 32))
    _unit(target, len(features))
    batch = np.asarray(batch)
    if (
        batch.dtype.kind not in "iu"
        or batch.shape != (96, 64)
        or (batch < 0).any()
        or (batch >= len(features)).any()
    ):
        raise ValueError("Expected 96 batches of 64 valid row indices")
    x = features.detach()
    y = target.detach()
    weights = torch.nn.Parameter(torch.zeros(33, dtype=torch.float64))
    optimizer = torch.optim.Adam([weights], lr=0.02)
    history = np.empty((96, 2), dtype=np.float64)
    for step, idx in enumerate(batch.astype(np.int64, copy=False)):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(_logits(x[idx], weights), y[idx])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([weights], 1.0, error_if_nonfinite=True)
        history[step] = loss.item(), norm.item()
        optimizer.step()
    _check(weights, (33,))
    if not np.isfinite(history).all():
        raise ArithmeticError("Nonfinite gate fit")
    return weights.detach(), history
