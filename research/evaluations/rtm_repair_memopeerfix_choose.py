"""R8269. Ask other stored profiles whether to allow a disputed record's reversal."""

import numpy as np
from rtm_repair_memofollow_direct import _canonical, _unit


def choose(emb, bits, train):
    """Permit a reversal only if the opposite eight-state profile has more support.

    A caller must additionally check for a conflicting diagnostic reply. This
    decision uses only the training records and the wording embeddings.
    """
    emb, bits, train = map(np.asarray, (emb, bits, train))
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype not in (np.float32, np.float64)
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite floating point embeddings")
    profiles, _ = _canonical(bits, train)
    raw = _unit(emb.astype(np.float64, copy=False))
    centered = raw - raw[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= 1e-12] = 0
    vectors = _unit(centered)
    similarity = vectors[128:] @ vectors[:128].T
    top = similarity.max(axis=1, keepdims=True)
    index = (similarity >= top - 1e-12).argmax(axis=1).astype(np.int64)

    # Exclude the disputed record before choosing the scale of the peer votes.
    similarity[np.arange(128), index] = -np.inf
    weights = np.exp(16 * (similarity - similarity.max(axis=1, keepdims=True)))
    nearest = profiles[index, None, :]
    same = (nearest == profiles).all(axis=-1)
    opposite = (nearest == -profiles).all(axis=-1)
    votes = np.column_stack(((weights * same).sum(1), (weights * opposite).sum(1)))
    # Flipping just the nearest record exchanges the two peer groups.
    support = np.stack((votes, votes[:, ::-1]))
    return {
        "index": index,
        "support": support,
        "permit": support[..., 1] > support[..., 0] + 1e-12,
    }
