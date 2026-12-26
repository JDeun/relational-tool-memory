"""Independent replay of all 24 direct decisions for each possible rush reply."""

from itertools import product

import numpy as np

_TOL = 1e-12
_Q, _MAIN, _PARTNER = np.array(list(product((-1.0, 1.0), repeat=3))).T
_BASIS = np.column_stack((_Q, _MAIN, _PARTNER, _MAIN * _PARTNER))
_RULES = np.stack([s * column for column in _BASIS.T for s in (1, -1)])


def _states(bits, train, choice):
    for name, values, shape, upper in (
        ("bits", bits, (256, 8, 5), 1),
        ("train", train, (128, 8), 1),
        ("choice", choice, (128,), 7),
    ):
        if (
            values.shape != shape
            or values.dtype.kind not in ("biuf" if name == "train" else "iu")
            or (name == "train" and not np.isin(values, (0, 1)).all())
            or (values < 0).any()
            or (values > upper).any()
        ):
            raise ValueError(name)
    main = bits[..., 0] != bits[..., 1]
    partner = bits[..., 2] != bits[..., 3]
    state = 4 * bits[..., 4].astype(np.int64) + 2 * main + partner
    if not (np.sort(state, axis=1) == np.arange(8)).all():
        raise ValueError("Expected all eight states in each sentence")
    return state


def _similarity(emb):
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or emb.shape[1] < 1
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("emb")
    vectors = emb.astype(np.float64, copy=True)
    # Normalize directions before computing the training-only center.
    scale = np.max(np.abs(vectors), axis=1, keepdims=True)
    vectors /= np.where(scale > 0, scale, 1)
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.where(length > 0, length, 1)
    vectors -= vectors[:128].mean(axis=0)
    length = np.linalg.norm(vectors, axis=1)
    vectors[length <= _TOL] = 0
    vectors[length > _TOL] /= length[length > _TOL, None]
    return vectors[128:] @ vectors[:128].T


def _winner(scores):
    return np.flatnonzero(scores >= scores.max() - _TOL)[0]


def checkdirect(emb, bits, train, choice, coeff, margins):
    """Return signed margins in original evaluation order, before answer selection."""
    states = _states(bits, train, choice)
    for name, x, shape in (
        ("coeff", coeff, (128, 3, 4)),
        ("margins", margins, (128, 8, 11)),
    ):
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError(name)
    similarity = _similarity(emb)
    profiles = np.empty((128, 8), dtype=np.float64)
    for i in range(128):
        profiles[i, states[i]] = 2.0 * train[i] - 1

    out = np.empty((128, 2, 8, 24), dtype=np.float64)
    for i, order in enumerate(states[128:]):
        queried = choice[i]
        for answer in (0, 1):
            row = out[i, answer]
            sign = 2 * answer - 1
            row[:, 0] = _BASIS[order] @ coeff[i, answer + 1]
            peers = np.flatnonzero(profiles[:, queried] == sign)
            if not peers.size:
                raise ValueError("No training example supports this answer")
            peer = peers[_winner(similarity[i, peers])]
            row[:, 1] = profiles[peer, order]

            # Filter in canonical order, then align each signed rule with
            # the observed state permutation used by the supplied margins.
            compatible = _RULES[_RULES[:, queried] == sign][:, order]
            for j in range(11):
                score = (compatible * margins[i, :, j]).mean(axis=1)
                row[:, 2 + 2 * j] = compatible[_winner(score)]
                weights = np.exp(8 * (score - score.max()))
                row[:, 3 + 2 * j] = weights @ compatible / weights.sum()
    out[np.abs(out) <= _TOL] = 0
    return out
