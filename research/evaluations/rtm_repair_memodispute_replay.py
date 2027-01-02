"""Independent reconstruction of a binary clarification and both reply branches."""

import numpy as np

_TOL = 1e-12


def _canonical(bits):
    old, new, partner_old, partner_new, q = np.moveaxis(bits.astype(np.int64), 2, 0)
    state = 4 * q + 2 * (old ^ new) + (partner_old ^ partner_new)
    if not (np.sort(state, axis=1) == np.arange(8)).all():
        raise ValueError("Every sentence must cover all eight states once")
    return state


def _profiles(labels):
    # State numbers count up with the partner change as the least significant bit.
    q, main, partner = 2 * ((np.arange(8) >> np.array([[2], [1], [0]])) & 1) - 1
    basis = np.stack((q, main, partner, main * partner))
    signed = 2.0 * labels - 1
    coefficients = signed @ basis.T / 8
    # All permitted profiles are signed unit vectors in this basis. A profile
    # outside the span could have the same projection, so check the table too.
    legal = np.concatenate((np.eye(4), -np.eye(4)))
    matches = (coefficients[:, None, :] == legal).all(axis=2)
    if not matches.any(axis=1).all() or not np.array_equal(
        coefficients @ basis, signed
    ):
        raise ValueError("Training labels must encode one signed rule per sentence")
    if not matches.any(axis=0).all():
        raise ValueError("Expected all eight training rules")
    return coefficients


def _normalize(x):
    # Normalize without squaring large or tiny input coordinates directly.
    peak = np.abs(x).max(axis=1, keepdims=True)
    scaled = np.divide(x, peak, out=np.zeros_like(x), where=peak > 0)
    length = np.sqrt((scaled * scaled).sum(axis=1, keepdims=True))
    return np.divide(scaled, length, out=np.zeros_like(x), where=length > 0)


def replay(emb, bits, train):
    """Infer from training profiles alone and retain the original test row order."""
    emb, bits, train = map(np.asarray, (emb, bits, train))
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or emb.shape[1] == 0
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite floating-point embeddings")
    for name, x, shape in (("bits", bits, (256, 8, 5)), ("train", train, (128, 8))):
        if x.shape != shape or x.dtype.kind not in "iu" or not np.isin(x, (0, 1)).all():
            raise ValueError(f"Invalid binary integer {name}")
    state = _canonical(bits)
    labels = np.take_along_axis(train, state[:128].argsort(axis=1), axis=1)
    profiles = _profiles(labels)

    unit = _normalize(emb.astype(np.float64, copy=False))
    centered = unit - unit[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= _TOL] = 0
    vectors = _normalize(centered)
    cosine = vectors[128:] @ vectors[:128].T
    peak = cosine.max(axis=1, keepdims=True)
    nearest = (cosine >= peak - _TOL).argmax(axis=1)
    prior = np.exp(16 * (cosine - peak))
    prior /= prior.sum(axis=1, keepdims=True)
    distance = np.abs(prior @ labels - 0.5)
    choice = (distance <= distance.min(axis=1, keepdims=True) + _TOL).argmax(axis=1)

    # Treat each possible reply as a separate branch of the same prior.
    responses = labels[:, choice].T
    weights = np.empty((128, 3, 128), np.float64)
    weights[:, 0] = prior
    for bit in (0, 1):
        mass = prior * (responses == bit)
        weights[:, bit + 1] = mass / mass.sum(axis=1, keepdims=True)
    return {
        "choice": choice,
        "weights": weights,
        "coeff": weights @ profiles,
        "nearest": profiles[nearest],
        "states": state[128:],
    }
