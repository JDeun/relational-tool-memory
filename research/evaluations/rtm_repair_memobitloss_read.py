"""Direct readers for a noisy report under whole-profile and per-action loss."""

import numpy as np
from rtm_repair_memofollow_direct import _TOL, _canonical, _unit

# Columns are canonical states. Rule rows are +q,-q,+m,-m,+p,-p,+mp,-mp.
_Q, _M, _P = np.indices((2, 2, 2)).reshape(3, 8)
_RULES = np.stack((_Q, 1 - _Q, _M, 1 - _M, _P, 1 - _P, 1 ^ _M ^ _P, _M ^ _P)).astype(
    bool
)


def _peaks(emb, profile):
    match = ((profile[:, None, :] > 0) == _RULES[None]).all(axis=-1)
    if not match.any(axis=1).all() or not match.any(axis=0).all():
        raise ValueError(
            "Expected all eight known rules and no other training profiles"
        )
    raw = _unit(emb.astype(np.float64, copy=False))
    centered = raw - raw[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= _TOL] = 0
    vectors = _unit(centered)
    similarity = vectors[128:] @ vectors[:128].T
    return np.column_stack([similarity[:, mask].max(axis=1) for mask in match.T])


def read(emb, bits, train, choice, beta, order, prob):
    """Return MAP-rule and marginal decisions for each possible reported bit."""
    emb, bits, train, choice, beta, order, prob = map(
        np.asarray, (emb, bits, train, choice, beta, order, prob)
    )
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite context vectors")
    if beta.ndim or beta.dtype.kind not in "iuf" or not np.isfinite(beta) or beta < 0:
        raise ValueError("Expected a finite nonnegative scalar beta")
    for name, labels, size, limit in (
        ("choice", choice, 128, 8),
        ("order", order, 8192, 128),
    ):
        if (
            labels.shape != (size,)
            or labels.dtype.kind not in "iu"
            or (labels < 0).any()
            or (labels >= limit).any()
        ):
            raise ValueError(name)
    if (
        prob.shape != (8192,)
        or prob.dtype != np.float64
        or not ((prob > 0) & (prob < 1)).all()
    ):
        raise ValueError(
            "Expected one reliability strictly between zero and one per case"
        )

    profile, states = _canonical(bits, train)
    logits = float(beta) * _peaks(emb, profile)
    proposed = _RULES[:, choice].T[order]
    agrees = proposed[:, None, :] == np.array([False, True])[None, :, None]
    p = prob[:, None, None]
    joint = logits[order, None, :] + np.where(agrees, np.log(p), np.log1p(-p))
    centered = joint - joint.max(axis=-1, keepdims=True)
    winner = (centered >= -_TOL).argmax(axis=-1)
    weights = np.exp(centered)
    weights /= weights.sum(axis=-1, keepdims=True)
    marginal = weights @ _RULES > 0.5 + _TOL

    # The check is canonical, but the caller scores the original state order.
    rows = states[order, None, :]
    return np.stack(
        (_RULES[winner[..., None], rows], np.take_along_axis(marginal, rows, axis=2)),
        axis=-1,
    )
