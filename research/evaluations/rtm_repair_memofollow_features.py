"""Shared signed features and leave-one-out condition estimates for R8167."""

import numpy as np
from rtm_repair_memofollow_direct import _TOL, _unit


def basis(bits):
    """Signed quantity, main change, partner change and their interaction."""
    bits = np.asarray(bits)
    if (
        bits.shape != (256, 8, 5)
        or bits.dtype.kind not in "iu"
        or not np.isin(bits, (0, 1)).all()
    ):
        raise ValueError("Expected binary integer bits of shape (256, 8, 5)")
    old, new, partner_old, partner_new, high = np.moveaxis(
        bits.astype(np.int64, copy=False), 2, 0
    )
    main = old ^ new
    partner = partner_old ^ partner_new
    state = 4 * high + 2 * main + partner
    if not (np.sort(state, axis=1) == np.arange(8)).all():
        raise ValueError("Every condition must cover all eight canonical states")
    q, m, p = 2 * high - 1, 2 * main - 1, 2 * partner - 1
    return np.stack((q, m, p, m * p), axis=-1).astype(np.float64)


def coefficients(emb, bits, train):
    """Estimate four weights per sentence, excluding each training row's own labels."""
    emb, train = np.asarray(emb), np.asarray(train)
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype not in (np.float32, np.float64)
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite float32 or float64 embeddings")
    if (
        train.shape != (128, 8)
        or train.dtype.kind not in "iu"
        or not np.isin(train, (0, 1)).all()
    ):
        raise ValueError("Expected only 128 training profiles of eight binary actions")
    signed = 2 * train.astype(np.float64) - 1
    projected = (basis(bits)[:128] * signed[..., None]).mean(axis=1)

    # Keep the center fixed across leave-one-out fits, using no held-out data.
    raw = _unit(emb.astype(np.float64, copy=False))
    centered = raw - raw[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= _TOL] = 0
    vectors = _unit(centered)
    gram = vectors @ vectors[:128].T
    identity = np.eye(128)
    solution = np.linalg.solve(
        gram[:128] + 0.1 * identity, np.column_stack((projected, identity))
    )
    dual, inverse = solution[:, :4], solution[:, 4:]

    # PRESS: y_i - (A^-1 y)_i / (A^-1)_ii. Cancel the diagonal before
    # multiplying by labels so no numerical trace of y_i enters its prediction.
    leave = -inverse / np.diag(inverse)[:, None]
    np.fill_diagonal(leave, 0.0)
    return np.vstack((leave @ projected, gram[128:] @ dual))
