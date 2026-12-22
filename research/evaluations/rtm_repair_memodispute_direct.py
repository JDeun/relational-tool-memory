"""R8191. Direct profile controls conditioned on one trusted tool response."""

import numpy as np
import rtm_repair_memofollow_direct as base
from rtm_repair_memofollow_features import basis

NAMES = ("mean", "nearest") + tuple(
    name + suffix for name in base.NAMES for suffix in ("Max", "Soft")
)
_REPLIES = np.array([-1.0, 1.0])


def _best(scores):
    top = scores.max(axis=-1, keepdims=True)
    if not np.isfinite(top).all():
        raise ValueError("No compatible candidate for a possible response")
    return (top - scores <= base._TOL).argmax(axis=-1)


def _nearest(emb, profile, states, choice):
    unit = base._unit(emb.astype(np.float64, copy=False))
    centered = unit - unit[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= base._TOL] = 0
    vectors = base._unit(centered)
    sim = vectors[128:] @ vectors[:128].T
    # The queried state is canonical. Each output row follows its own
    # original presentation order, independent of training and query order.
    keep = profile[:, choice].T[:, None, :] == _REPLIES[:, None]
    row = _best(np.where(keep, sim[:, None, :], -np.inf))
    return profile[row[..., None], states[:, None, :]]


def _project(margins, features, states, choice):
    # The last axis is +q,-q,+m,-m,+p,-p,+mp,-mp in that order.
    rules = (features[..., None] * np.array([1.0, -1.0])).reshape(128, 8, 8)
    pos = (states == choice[:, None]).argmax(axis=1)
    keep = rules[np.arange(128), pos, None, :] == _REPLIES[:, None]
    score = np.einsum("nsr,nsm->nmr", rules, margins) / 8
    allowed = np.where(keep[:, :, None, :], score[:, None], -np.inf)
    winner = _best(allowed)
    hard = np.take_along_axis(rules[:, None], winner[:, :, None, :], axis=-1)
    weights = np.exp(8 * (allowed - allowed.max(axis=-1, keepdims=True)))
    weights /= weights.sum(axis=-1, keepdims=True)
    soft = np.einsum("nsr,namr->nasm", rules, weights)
    return hard, soft


def direct(emb, bits, train, choice, coeff):
    """Return both response branches in sentence, reply, state, method order."""
    emb, bits, train, choice, coeff = map(np.asarray, (emb, bits, train, choice, coeff))
    if (
        choice.shape != (128,)
        or choice.dtype.kind not in "iu"
        or (choice < 0).any()
        or (choice > 7).any()
    ):
        raise ValueError("Expected one canonical state per held-out condition")
    if (
        coeff.shape != (128, 3, 4)
        or coeff.dtype != np.float64
        or not np.isfinite(coeff).all()
    ):
        raise ValueError("Expected finite float64 prior and response coefficients")
    margins = base.direct(emb, bits, train)
    profile, states = base._canonical(bits, train)
    features = basis(bits)[128:]
    result = np.empty((128, 2, 8, len(NAMES)), np.float64)
    result[..., 0] = np.einsum("nsf,naf->nas", features, coeff[:, 1:])
    result[..., 1] = _nearest(emb, profile, states, choice)
    result[..., 2::2], result[..., 3::2] = _project(margins, features, states, choice)
    result[np.abs(result) <= base._TOL] = 0
    return result
