"""R5759/60. Shared class-conditional memory read over recent class frequencies."""

from numbers import Integral

import numpy as np
import torch
from torch.nn import functional as F

METHODS = ("hidden", "preMLP", "coefficients", "product", "mlp")
FP = torch.float64
STEPS = 48
BATCH_SIZE = 32


def initialize(seed):
    """Initialize 272 trainable parameters without changing the global RNG."""
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError("Expected an integer seed")
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    return [
        torch.nn.Parameter(torch.randn(2, 16, 8, generator=rng, dtype=FP) * 0.25),
        torch.nn.Parameter(torch.randn(16, generator=rng, dtype=FP) * 0.01),
    ]


def _check(x, shape):
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype != FP
        or x.device.type != "cpu"
        or not x.numel()
        or x.ndim != len(shape)
        or any(s is not None and s != v for s, v in zip(shape, x.shape, strict=True))
        or not torch.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite CPU float64 values of shape {shape}")


def _inputs(relation, query, base):
    _check(relation, (None, 3, 16))
    n = len(relation)
    _check(query, (n, 16))
    _check(base, (n, 3))
    if (base <= 0).any() or not torch.allclose(
        base.sum(-1), base.new_ones((n,)), rtol=0, atol=1e-12
    ):
        raise ValueError("Expected strictly positive base probability triples")


def _features(reader, z, kind):
    if kind in METHODS[:3]:
        # Flatten episodes and classes together for a single batched block call.
        h = reader.features(z.reshape(-1, 8, 2), kind)
        _check(h, (3 * len(z), 16))
        return h.reshape(len(z), 3, 16)
    if kind == "off":
        return z.new_zeros((len(z), 3, 16))
    a, b = (z / 0.1).unbind(-1)
    if kind == "product":
        cross = a * b
        return torch.cat((cross, cross.square()), dim=-1)
    if kind == "mlp":
        plus = (a + b).tanh() - b.tanh()
        minus = (a - b).tanh() - (-b).tanh()
        return torch.cat((plus, minus), dim=-1)
    raise ValueError("Unknown covariance read")


def forward(reader, relation, query, base, params, kind):
    """Return class logits, two writes per class, and the shared read features."""
    _inputs(relation, query, base)
    writer, head = params
    _check(writer, (2, 16, 8))
    _check(head, (16,))
    past = (8 * relation) @ writer[0]
    current = (4 * query) @ writer[1]
    raw = torch.stack((past, current[:, None].expand_as(past)), dim=-1)
    writes = 0.15 * raw.tanh()
    features = _features(reader, writes, kind)
    logits = base.log() + features @ head
    _check(logits, (len(relation), 3))
    return logits, writes, features


@torch.inference_mode(False)
@torch.enable_grad()
def fit(reader, relation, query, base, y, batch, seed, kind):
    """Fit just the shared writes and readout using fixed replacement batches."""
    if kind not in METHODS:
        raise ValueError("Expected a trainable covariance method")
    _inputs(relation, query, base)
    n = len(relation)
    labels, draws = np.asarray(y), np.asarray(batch)
    if (
        labels.shape != (n,)
        or labels.dtype.kind not in "iu"
        or not np.isin(labels, (0, 1, 2)).all()
        or draws.shape != (STEPS, BATCH_SIZE)
        or draws.dtype.kind not in "iu"
        or (draws < 0).any()
        or (draws >= n).any()
    ):
        raise ValueError("Expected class labels and 48 batches of 32 valid row indices")
    relation, query, base = relation.detach(), query.detach(), base.detach()
    target = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))
    indices = torch.from_numpy(np.ascontiguousarray(draws, dtype=np.int64))
    params = initialize(seed)
    optimizer = torch.optim.Adam(params, lr=0.02)
    history = np.empty((STEPS, 2), dtype=np.float64)
    for step, idx in enumerate(indices):
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = forward(
            reader, relation[idx], query[idx], base[idx], params, kind
        )
        loss = F.cross_entropy(logits, target[idx])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        history[step] = loss.item(), norm.item()
        optimizer.step()
    if not np.isfinite(history).all() or not all(
        torch.isfinite(v).all() for v in params
    ):
        raise ArithmeticError("Nonfinite covariance fit")
    return [v.detach() for v in params], history
