"""Soft evidence about which past example applies, before and after a single check."""

import numpy as np
from rtm_repair_memofollow_direct import _canonical, _unit
from rtm_repair_memofollow_features import basis


def beliefs(emb, bits, train):
    emb = np.asarray(emb)
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite context vectors")
    y, states = _canonical(bits, train)
    c = np.einsum("ij,ijk->ik", 2 * train.astype(float) - 1, basis(bits)[:128]) / 8
    if not np.all(abs(c).max(1) == 1) or len(np.unique(c, axis=0)) != 8:
        raise ValueError("Incomplete or unknown signed training hypotheses")
    raw = _unit(emb.astype(float))
    center = raw - raw[:128].mean(axis=0)
    center[np.linalg.norm(center, axis=1) <= 1e-12] = 0
    z = _unit(center)
    sim = z[128:] @ z[:128].T
    peak = sim.max(1, keepdims=True)
    nearest = c[(sim >= peak - 1e-12).argmax(1)]
    base = np.exp(16 * (sim - peak))
    base /= base.sum(1, keepdims=True)
    dist = np.abs(base @ (y > 0) - 0.5)
    choice = (dist <= dist.min(1, keepdims=True) + 1e-12).argmax(1)
    yes = y[:, choice].T > 0
    weights = np.stack((base, base * (~yes), base * yes), axis=1)
    weights /= weights.sum(2, keepdims=True)
    return {
        "choice": choice,
        "weights": weights,
        "coeff": weights @ c,
        "nearest": nearest,
        "states": states,
    }
