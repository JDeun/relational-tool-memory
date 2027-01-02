"""Transfer one response profile while excluding the query's training family."""

import numpy as np
from rtm_repair_memofollow_direct import _TOL, _unit
from rtm_repair_memofollow_features import basis


def _validate(emb, bits, train, group):
    emb, bits, train, group = map(np.asarray, (emb, bits, train, group))
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype not in (np.float32, np.float64)
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite float embeddings")
    for name, x, shape in (("bits", bits, (256, 8, 5)), ("train", train, (128, 8))):
        if x.shape != shape or x.dtype.kind not in "iu" or not np.isin(x, (0, 1)).all():
            raise ValueError(f"Invalid binary {name}")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected training group IDs 0 to 15 with eight rows each")
    return emb.astype(np.float64, copy=False), bits, train, group


def coefficients(emb, bits, train, group):
    """Return four signed coefficients and the selected training row per query."""
    emb, bits, train, group = _validate(emb, bits, train, group)
    signed = 2.0 * train - 1
    profiles = (basis(bits)[:128] * signed[..., None]).mean(axis=1)
    raw = _unit(emb)
    centered = raw - raw[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= _TOL] = 0
    vectors = _unit(centered)
    score = vectors @ vectors[:128].T
    score[:128][group[:, None] == group[None, :]] = -np.inf
    nearest = score.argmax(axis=1)
    return profiles[nearest], nearest


def replay(emb, bits, train, group):
    """Recover canonical truth tables and search each allowed training subset."""
    emb, bits, train, group = _validate(emb, bits, train, group)
    main = bits[..., 0] != bits[..., 1]
    partner = bits[..., 2] != bits[..., 3]
    state = 4 * bits[..., 4].astype(np.int64) + 2 * main + partner
    order = state.argsort(axis=1)
    if not (np.take_along_axis(state, order, axis=1) == np.arange(8)).all():
        raise ValueError("Every condition must cover all eight states")
    table = np.take_along_axis(train, order[:128], axis=1)
    # Columns of the ordered truth table are 000, 001, ..., 111.
    contrasts = np.array(
        [
            [-1, -1, -1, -1, 1, 1, 1, 1],
            [-1, -1, 1, 1, -1, -1, 1, 1],
            [-1, 1, -1, 1, -1, 1, -1, 1],
            [1, -1, -1, 1, 1, -1, -1, 1],
        ],
        np.float64,
    )
    profiles = (2.0 * table - 1) @ contrasts.T / 8

    def normalized(matrix):
        peak = np.abs(matrix).max(axis=1, keepdims=True)
        scaled = np.divide(matrix, peak, out=np.zeros_like(matrix), where=peak != 0)
        length = np.sqrt(np.sum(scaled**2, axis=1, keepdims=True))
        return np.divide(scaled, length, out=np.zeros_like(matrix), where=length != 0)

    vectors = normalized(emb)
    vectors -= vectors[:128].sum(axis=0) / 128
    vectors[np.sum(vectors**2, axis=1) <= 1e-24] = 0
    unit = normalized(vectors)
    similarity = unit @ unit[:128].T
    nearest = np.empty(256, np.int64)
    for i, row in enumerate(similarity):
        allowed = np.flatnonzero(group != group[i]) if i < 128 else np.arange(128)
        nearest[i] = allowed[np.argmax(row[allowed])]
    return profiles[nearest], nearest
