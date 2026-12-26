"""A label-free twelve-coordinate frame for unit layer-5 states."""

import numpy as np
import torch
from rtm_repair_memodaydory_site_fit import _unit

RANK = 12


def fit(h, t):
    """Learn the frame and population scales without the held tool."""
    if (
        not isinstance(h, np.ndarray)
        or h.ndim != 5
        or h.shape[:4] != (8, 6, 2, 2)
        or h.shape[-1] < RANK
        or h.dtype != np.float32
        or not np.isfinite(h).all()
        or type(t) is not int
        or t not in range(8)
    ):
        raise ValueError(
            "Expected eight FP32 tools of width at least 12 and a held tool"
        )
    rows = _unit(h[np.arange(8) != t].reshape(-1, h.shape[-1]).astype(np.float64))
    center = rows.mean(axis=0)
    _, s, vh = np.linalg.svd(rows - center, full_matrices=False)
    basis = vh[:RANK].T.copy()
    pivot = np.argmax(np.abs(basis), axis=0)
    basis *= np.where(basis[pivot, np.arange(RANK)] < 0, -1.0, 1.0)
    scale = np.maximum(s[:RANK] / np.sqrt(len(rows)), 1e-4)
    return {"center": center, "basis": basis, "scale": scale}


def _check(v, shape):
    if (
        not isinstance(v, torch.Tensor)
        or v.device.type != "cpu"
        or v.layout != torch.strided
        or v.dtype != torch.float64
        or v.shape != shape
        or not torch.isfinite(v).all()
    ):
        raise ValueError("Expected shape-matched finite CPU FP64 tensors")


def _frame(x, p):
    if not isinstance(x, torch.Tensor) or x.ndim < 1 or x.shape[-1] < RANK:
        raise ValueError("Invalid state width")
    d = x.shape[-1]
    if not isinstance(p, dict) or p.keys() != {"center", "basis", "scale"}:
        raise ValueError("Expected a fitted basis dictionary")
    _check(x, x.shape)
    _check(p["center"], (d,))
    _check(p["basis"], (d, RANK))
    _check(p["scale"], (RANK,))
    if (p["scale"] <= 0).any():
        raise ValueError("Coordinate scales must be positive")


def encode(x, p):
    """Project an already unit-normalized state without further normalization."""
    _frame(x, p)
    return ((x - p["center"]) @ p["basis"]) / p["scale"]


def lift(x, delta, p):
    """Add a coordinate displacement, retaining the ambient orthogonal component."""
    _frame(x, p)
    _check(delta, (*x.shape[:-1], RANK))
    return x + (delta * p["scale"]) @ p["basis"].T
