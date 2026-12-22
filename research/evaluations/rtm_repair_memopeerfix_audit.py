"""R8271. Rebuild correction permissions from stored profiles and public probes."""

from math import fsum

import numpy as np

_TOL = 1e-12


def _canonical(bits, train, choice):
    for values, shape in ((bits, (256, 8, 5)), (train, (128, 8))):
        if (
            values.shape != shape
            or values.dtype.kind not in "biu"
            or not np.isin(values, (0, 1)).all()
        ):
            raise ValueError("Invalid binary receipts or training actions")
    if (
        choice.shape != (128,)
        or choice.dtype.kind not in "iu"
        or not ((choice >= 0) & (choice < 8)).all()
    ):
        raise ValueError("Expected a canonical probe index for each request")
    old, new, a, b, q = bits.astype(np.int64).transpose(2, 0, 1)
    states = 4 * q + 2 * (old != new) + (a != b)
    if not (np.sort(states, axis=1) == np.arange(8)).all():
        raise ValueError("Expected each canonical state exactly once")
    answers = np.take_along_axis(train, states[:128].argsort(axis=1), axis=1)
    return answers.astype(bool)


def _directions(emb):
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected finite sentence embeddings")
    vectors = emb.astype(np.float64, copy=True)
    scale = np.max(np.abs(vectors), axis=1, keepdims=True)
    vectors /= np.where(scale > 0, scale, 1)
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.where(norm > 0, norm, 1)
    vectors -= vectors[:128].mean(axis=0)
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norm, out=np.zeros_like(vectors), where=norm > _TOL)


def audit(emb, bits, train, choice, x):
    """Verify peer evidence and correction paths under both possible reports."""
    profile = _canonical(bits, train, choice)
    directions = _directions(emb)
    cosine = directions[128:] @ directions[:128].T
    index = np.empty(128, dtype=np.int64)
    support = np.empty((2, 128, 2), dtype=np.float64)
    permit = np.empty((2, 128), dtype=bool)
    reverse = np.zeros((2, 128, 2, 3), dtype=bool)

    for i, row in enumerate(cosine):
        nearest = np.flatnonzero(row >= row.max() - _TOL)[0]
        index[i] = nearest
        peers = np.arange(128) != nearest
        scores = row[peers]
        weights = np.exp(16 * (scores - scores.max()))
        # Count differences over the complete profile. Matches on only the
        # queried state have no bearing on support for a full reversal.
        for version, stored in enumerate((profile[nearest], ~profile[nearest])):
            distance = np.count_nonzero(profile[peers] != stored, axis=1)
            same = fsum(weights[distance == 0])
            opposite = fsum(weights[distance == 8])
            support[version, i] = same, opposite
            permit[version, i] = opposite > same + _TOL
            conflict = int(not stored[choice[i]])
            reverse[version, i, conflict, 0] = permit[version, i]
            reverse[version, i, conflict, 1] = True

    result = {"index": index, "support": support, "permit": permit, "reverse": reverse}
    for name, expected in result.items():
        observed = np.asarray(x[name])
        if observed.shape != expected.shape or observed.dtype != expected.dtype:
            raise AssertionError(f"Invalid shape or dtype for {name}")
        if name == "support":
            np.testing.assert_allclose(
                observed, expected, atol=_TOL, rtol=0, err_msg=name
            )
        else:
            np.testing.assert_array_equal(observed, expected, err_msg=name)
    return result
