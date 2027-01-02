"""R8199. Independent check of crossed intervals for unreliable reports."""

import numpy as np

_DENOM = 8192 * 7
_DRAWS = 4096


def _weights(seed):
    rng = np.random.default_rng(seed)
    streams = rng.integers(32, size=(_DRAWS, 32))
    wording = rng.integers(8, size=(_DRAWS, 2, 8))
    wording[:, 1] += 8

    def multiplicity(ids, size):
        offsets = size * np.arange(_DRAWS)[:, None]
        indices = ids.reshape(_DRAWS, -1) + offsets
        return np.bincount(indices.ravel(), minlength=_DRAWS * size).reshape(
            _DRAWS, size
        )

    return multiplicity(streams, 32), multiplicity(wording, 16)


def _interval(hits, group, seed):
    # Aggregate paired differences per cell, keeping every direct opponent
    # until the final draw. This avoids choosing a winner within a cell.
    cells = np.zeros((32, 16, 2, 5, 26), dtype=np.int64)
    np.add.at(cells, (np.arange(8192) // 256, group), hits.transpose(1, 0, 2, 3))
    reference = cells[..., 0, 0, None]
    rivals = np.concatenate(
        (cells[..., 1:, 0], cells[..., 0, 1:2], cells[..., 2:].reshape(32, 16, 2, 120)),
        axis=-1,
    )
    differences = (reference - rivals).reshape(512, -1).astype(np.float64)
    streams, wording = _weights(seed)
    draws = np.empty((_DRAWS, 2, 6))
    # Integer-valued sums never exceed 57,344 in magnitude, so a float64
    # matrix product gives exact counts before the final division.
    for start in range(0, _DRAWS, 256):
        sl = slice(start, start + 256)
        crossed = streams[sl, :, None] * wording[sl, None, :]
        paired = (crossed.reshape(256, 512) @ differences).reshape(256, 2, 125)
        draws[sl, :, :5] = paired[..., :5]
        draws[sl, :, 5] = paired[..., 5:].min(axis=-1)
    return np.percentile(draws / _DENOM, [2.5, 97.5], axis=0).transpose(1, 2, 0)


def check(hits, group, seed, score):
    """Verify a single registered environment without reading any score files."""
    if seed not in (819704, 819705, 820004, 820005, 820904, 820905):
        raise ValueError("Unregistered environment bootstrap seed")
    if (
        hits.shape != (2, 8192, 5, 26)
        or hits.dtype.kind not in "iu"
        or (hits < 0).any()
        or (hits > 7).any()
    ):
        raise ValueError(
            "Expected 0 to 7 correct actions per reader, strategy and case"
        )
    if (
        group.shape != (8192,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(
            np.sort(group.reshape(32, 256), axis=1),
            np.tile(np.repeat(np.arange(16), 16), (32, 1)),
        )
    ):
        raise ValueError("Expected 16 cases per wording family in every stream")
    counts = hits.sum(axis=1, dtype=np.int64)
    gaps = np.empty((2, 6), np.int64)
    for model, total in enumerate(counts):
        primary = total[0, 0]
        gaps[model, :4] = primary - total[1:, 0]
        gaps[model, 4] = primary - total[0, 1]
        gaps[model, 5] = primary - total[:, 2:].max()
    interval = _interval(hits, group, seed)
    # Compare integer margins in thousandths before rounding any rate.
    threshold = np.array([10, 10, 5, 5, 10, 10])
    passes = (1000 * gaps >= threshold * _DENOM) & (interval[..., 0] > 0)
    verified = {
        "counts": counts,
        "delta": gaps / _DENOM,
        "interval": interval,
        "improved": passes[:, :4].all(axis=1),
        "internal": passes[:, 4:].all(axis=1),
    }
    for key, expected in verified.items():
        value = np.asarray(score[key])
        kinds = "iu" if key == "counts" else expected.dtype.kind
        if value.shape != expected.shape or value.dtype.kind not in kinds:
            raise AssertionError(f"Unexpected shape or dtype for {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(value, expected, atol=1e-12, rtol=0, err_msg=key)
        else:
            np.testing.assert_array_equal(value, expected, err_msg=key)
    return verified
