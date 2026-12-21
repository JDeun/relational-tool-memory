"""R7291–93. Reconstruct the usefulness fits and display-local decisions in NumPy."""

import numpy as np
from rtm_repair_reliant_audit import _read, _routes, _vote
from rtm_repair_reweigh_check import read

_TOL = 1e-12
_VIEW = (128, 2, 2)
_PATHS = (17, 4, 2, 2, 2, 16, 2)


def features(data, hidden):
    """Build predictors using only route, neutral markers and paired records."""
    slot, receipt = _routes(data)
    part = read(data, hidden)[1][0]
    gram = np.asarray(data["gram"], dtype=float)
    cross = np.asarray(data["cross"], dtype=float)
    x = np.empty((*_VIEW, 7))
    x[..., 0] = 1
    x[..., 1] = abs(part)
    x[..., 2] = part**2
    for i in (0, 1):
        denominator = 1 - gram[slot, :, i, i + 2]
        diff = cross[:, :, i] - cross[:, :, i + 2]
        channel = np.divide(
            diff, denominator, out=np.zeros_like(diff), where=denominator > _TOL
        ).clip(-1, 1)
        direction = receipt[slot, i, None] * np.array([1, -1])
        alignment = direction * _vote(part[..., i])
        x[:, :, i, 3:] = alignment[..., None] * channel[:, None]
    return x, part


def fit(train):
    """Use ridge as an augmented least-squares system with a free intercept."""
    samples, targets = [], []
    for data, hidden in train:
        index = np.asarray(data["index"])
        if index.shape != (128, 3) or not np.isin(index[:, 2], [0, 1]).all():
            raise ValueError("Need a binary training outcome for each request")
        x, part = features(data, hidden)
        # A response is correct when the display's chosen index equals the
        # known tool index after reversing the second presentation.
        visible = index[:, 2:3].astype(int) ^ np.arange(2)
        vote = _vote(part)
        correct = (vote < 0) == visible[..., None]
        samples.append(x.reshape(-1, 7))
        targets.append(np.where(vote == 0, 0.5, correct).ravel())
    if not samples:
        raise ValueError("Empty training panel")
    x = np.vstack(samples)
    y = np.concatenate(targets)
    beta = np.zeros((2, 7))
    for row, size in enumerate((3, 7)):
        penalty = np.sqrt(8) * np.eye(size)[1:]
        design = np.vstack((x[:, :size], penalty))
        rhs = np.pad(y, (0, size - 1))
        beta[row, :size] = np.linalg.lstsq(design, rhs, rcond=None)[0]
    return beta


def probability(x, beta):
    """Return clipped predictions for the small and full designs, respectively."""
    source = {"features": x, "coefficients": beta}
    x = _read(source, "features", (*_VIEW, 7))
    beta = _read(source, "coefficients", (2, 7))
    return np.einsum("...k,mk->m...", x, beta).clip(0, 1)


def select(u, part, confidence, slot):
    """Choose bypass, original weights, exchanged weights or equal weights."""
    values = {"u": u, "part": part, "confidence": confidence}
    u = _read(values, "u", _VIEW)
    part = _read(values, "part", _VIEW)
    confidence = _read(values, "confidence", _PATHS)
    slot = np.asarray(slot)
    if (
        slot.shape != (128,)
        or slot.dtype.kind not in "iu"
        or (slot >= 16).any()
        or (slot < 0).any()
        or ((u < 0) | (u > 1)).any()
        or (abs(part) > 1).any()
        or ((confidence < -_TOL) | (confidence > 1 + _TOL)).any()
    ):
        raise ValueError("Invalid slot, probability or projection")
    trust = confidence.reshape(-1, 16, 2)[:, slot, None]
    rank = (2 * trust - 1) * (2 * u - 1)
    original = abs(part)
    same = original.argmax(-1) == rank.argmax(-1)
    ties = (np.ptp(rank, axis=-1) <= _TOL) | (np.ptp(original, axis=-1) <= _TOL)
    active = (trust.min(-1) >= 0.75 - _TOL) & (rank.max(-1) > _TOL)
    return np.select([~active, ties, same], [0, 3, 1], default=2).astype(np.int8)
