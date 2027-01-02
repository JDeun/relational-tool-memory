"""Candidate-wise relation memory with early, late and disabled reads."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_TRAIN = ("inside", "late", "refit")
_BATCH = 128


def _arrays(old, recent, keep):
    old, recent, keep = (
        np.ascontiguousarray(x, dtype=np.float64) for x in (old, recent, keep)
    )
    if old.ndim != 3 or old.shape[1] != 8 or old.shape[2] < 2 or not len(old):
        raise ValueError("expected old shape [B,8,W] with B>0 and W>=2")
    batch, _, width = old.shape
    if recent.shape != (batch, 2, width) or keep.shape != (batch, width):
        raise ValueError("expected recent [B,2,W] and keep [B,W]")
    if not all(np.all((x == 0) | (x == 1)) for x in (old, recent, keep)):
        raise ValueError("agreement and membership must be binary")
    if not keep.any(axis=1).all():
        raise ValueError("every field needs a surviving source")
    return old, recent, keep


def _check_mode(state, mode):
    required = "inside" if mode in ("off", "reverse") else mode
    if required not in _TRAIN or state["mode"] != required:
        raise ValueError("mode incompatible with training checkpoint")


def _initial(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        local = nn.Linear(4, 16, dtype=torch.float64)
        return {
            "local": local.weight,
            "bias": local.bias,
            "read": nn.Linear(4, 16, bias=False, dtype=torch.float64).weight,
            "out": nn.Linear(16, 1, bias=False, dtype=torch.float64).weight,
            "sharp": nn.Parameter(torch.zeros((), dtype=torch.float64)),
            "scale": nn.Parameter(torch.zeros((), dtype=torch.float64)),
        }


def _logits(old, recent, keep, w, mode):
    e = (1 - old).sum(1)
    r = (1 - recent).sum(1)
    features = torch.stack((e / 8, r / 2, (e + r) / 10, keep), dim=-1)
    local = F.linear(features, w["local"], w["bias"])
    if mode in ("off", "refit"):
        hidden = local.tanh()
    else:
        m = (-w["sharp"].exp() * e).softmax(dim=1)
        if mode == "reverse":
            m = m.flip(1)
        context = torch.stack(
            (m, *((m * z).sum(1, keepdim=True).expand_as(m) for z in (r / 2, m, keep))),
            dim=-1,
        )
        read = F.linear(context, w["read"])
        hidden = local.tanh() + read if mode == "late" else (local + read).tanh()
    scores = -w["scale"].exp() * (e + r) + F.linear(hidden, w["out"]).squeeze(-1)
    return scores.masked_fill(keep == 0, -torch.inf)


def fit(old, recent, keep, truth, seed, mode):
    """Train once in input order. The two intervention modes reuse inside weights."""
    if mode not in _TRAIN:
        raise ValueError("fit requires inside, late or refit")
    old, recent, keep = _arrays(old, recent, keep)
    truth = np.asarray(truth)
    if truth.shape != (len(old),) or not np.issubdtype(truth.dtype, np.integer):
        raise ValueError("truth must be a vector of integer source indices")
    if (
        np.any((truth < 0) | (truth >= old.shape[2]))
        or not keep[np.arange(len(old)), truth].all()
    ):
        raise ValueError("truth must refer to a surviving source")
    torch.set_num_threads(1)
    inputs = tuple(torch.from_numpy(x) for x in (old, recent, keep))
    targets = torch.from_numpy(np.ascontiguousarray(truth, dtype=np.int64))
    w = _initial(seed)
    optimizer = torch.optim.AdamW(w.values(), lr=0.016, weight_decay=0.01)
    losses = []
    for start in range(0, len(old), _BATCH):
        rows = slice(start, start + _BATCH)
        optimizer.zero_grad(set_to_none=True)
        scores = _logits(*(x[rows] for x in inputs), w, mode)
        loss = F.cross_entropy(scores, targets[rows])
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    return {
        "mode": mode,
        "seed": int(seed),
        "loss": losses,
        "weights": {k: v.detach().tolist() for k, v in w.items()},
    }


@torch.inference_mode()
def predict(old, recent, keep, state, mode):
    """Return masked class probabilities from the native model."""
    _check_mode(state, mode)
    torch.set_num_threads(1)
    inputs = (torch.from_numpy(x) for x in _arrays(old, recent, keep))
    w = {
        k: torch.as_tensor(v, dtype=torch.float64) for k, v in state["weights"].items()
    }
    return _logits(*inputs, w, mode).softmax(dim=1).numpy()


def external(old, recent, keep, state, mode):
    """Independently recompute the fitted function in NumPy."""
    _check_mode(state, mode)
    old, recent, keep = _arrays(old, recent, keep)
    w = {k: np.asarray(v, dtype=np.float64) for k, v in state["weights"].items()}
    e = 8 - old.sum(axis=1)
    r = 2 - recent.sum(axis=1)
    x = np.stack([e / 8, r / 2, (e + r) / 10, keep], axis=2)
    local = x @ w["local"].T + w["bias"]
    if mode in ("off", "refit"):
        hidden = np.tanh(local)
    else:
        m = np.exp(-np.exp(w["sharp"]) * (e - e.min(axis=1, keepdims=True)))
        m /= m.sum(axis=1, keepdims=True)
        if mode == "reverse":
            m = m[:, ::-1]
        context = np.empty_like(x)
        context[:, :, 0] = m
        context[:, :, 1] = np.sum(m * r, axis=1, keepdims=True) / 2
        context[:, :, 2] = np.sum(m**2, axis=1, keepdims=True)
        context[:, :, 3] = np.sum(m * keep, axis=1, keepdims=True)
        read = context @ w["read"].T
        hidden = np.tanh(local) + read if mode == "late" else np.tanh(local + read)
    scores = (hidden @ w["out"].T)[:, :, 0] - np.exp(w["scale"]) * (e + r)
    scores[keep == 0] = -np.inf
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)
