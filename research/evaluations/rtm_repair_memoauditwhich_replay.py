"""Independent replay of the retrieved record and 24 no-current-report readers."""

import numpy as np
from rtm_repair_memodispute_checkdirect import _states
from rtm_repair_memodispute_replay import _normalize, _profiles

_TOL = 1e-12


def _transfers(vectors, centered):
    """Linear maps from stored signed profiles to each reader's eight margins."""
    gram = vectors @ vectors[:128].T
    similarity = gram[128:]
    ranked = np.sort(similarity, axis=1)
    for k in (1, 5):
        offset = similarity - ranked[:, [-k]]
        above = offset > _TOL
        tied = np.abs(offset) <= _TOL
        remaining = k - above.sum(axis=1, keepdims=True)
        yield (above + tied * (remaining / tied.sum(axis=1, keepdims=True))) / k

    def regression(kernel, penalty):
        # Solve once for weights per test request, independent of all answers.
        return np.linalg.solve(kernel[:128] + penalty * np.eye(128), kernel[128:].T).T

    yield regression(gram, 0.1)
    if centered:
        yield regression(gram, 1.0)
    lengths = (vectors * vectors).sum(axis=1)
    distance = np.maximum(0, 0.5 * (lengths[:, None] + lengths[None, :128]) - gram)
    for scale in (1, 4, 16) if centered else (4,):
        yield regression(np.exp(-scale * distance), 0.1)


def _read(weights, profiles, displayed):
    # The two single-profile readers precede eleven hard/soft rule projections.
    margins = weights @ profiles
    margins[np.abs(margins) <= _TOL] = 0
    q, m, p = 2 * ((np.arange(8) >> np.array([[2], [1], [0]])) & 1) - 1
    rules = np.stack([sign * axis for axis in (q, m, p, m * p) for sign in (1, -1)])
    strength = (margins[2:] @ rules.T) / 8
    relative = strength - strength.max(axis=-1, keepdims=True)
    winner = (relative >= -_TOL).argmax(axis=-1)
    mass = np.exp(8 * relative)
    soft = (mass @ rules) / mass.sum(axis=-1, keepdims=True)
    canonical = np.empty((24, 128, 8), dtype=bool)
    canonical[:2] = margins[:2] > 0
    canonical[2::2] = rules[winner] > 0
    canonical[3::2] = soft > _TOL
    return np.take_along_axis(
        canonical.transpose(1, 2, 0), displayed[..., None], axis=1
    )


def replay(emb, bits, train, choice):
    """Replay each request with its own nearest record intact or inverted."""
    emb, bits, train, choice = map(np.asarray, (emb, bits, train, choice))
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite embedding vectors")
    states = _states(bits, train, choice)
    canonical = np.take_along_axis(train, states[:128].argsort(axis=1), axis=1)
    labels = _profiles(canonical)
    profiles = 2.0 * canonical - 1
    raw = _normalize(emb.astype(np.float64))
    center = raw - raw[:128].mean(axis=0)
    center[np.linalg.norm(center, axis=1) <= _TOL] = 0
    unit = _normalize(center)
    cosine = unit[128:] @ unit[:128].T
    top = cosine.max(axis=1, keepdims=True)
    index = (cosine >= top - _TOL).argmax(axis=1).astype(np.int64)
    second = np.partition(cosine, -2, axis=1)[:, -2]
    gap = 16 * (top[:, 0] - second)
    stored = canonical[index, choice].astype(bool)

    prior = np.exp(16 * (cosine - top))
    prior /= prior.sum(axis=1, keepdims=True)
    nearest = np.eye(128)[index]
    weights = np.stack(
        (prior, nearest, *_transfers(unit, True), *_transfers(raw, False))
    )
    clean = _read(weights, profiles, states[128:])
    # All pre-projection readers are linear in stored outcomes. Negating
    # just the matching coefficient in each test row simulates exactly one
    # record inversion, without altering any other request's memory.
    if any(
        np.count_nonzero((labels == labels[i]).all(axis=1)) == 1
        for i in np.unique(index)
    ):
        raise ValueError("Inversion would remove the only example of a signed rule")
    weights[:, np.arange(128), index] *= -1
    flipped = _read(weights, profiles, states[128:])
    return {
        "index": index,
        "gap": gap,
        "stored": np.stack((stored, ~stored)),
        "past": np.stack((clean, flipped)),
    }
