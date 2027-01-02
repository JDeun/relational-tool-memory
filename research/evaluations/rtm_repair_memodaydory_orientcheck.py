"""Independent full-hidden replay of paired writer directions and lengths."""

import numpy as np


def _validate(raw, group, prior, source, arrays):
    if (
        group.shape != (64,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or not np.array_equal(group[::2], group[1::2])
    ):
        raise ValueError("Both sides of each pair must share one of eight folds")
    jac = raw["pre"]
    if jac.ndim != 2 or jac.shape[0] != 64 or jac.shape[1] < 4:
        raise ValueError("Expected 64 hidden gradients")
    if (
        raw["base"].shape != (64,)
        or raw["norm"].shape != (64,)
        or (raw["norm"] <= 0).any()
        or not all(np.isfinite(raw[k]).all() for k in ("pre", "base", "norm"))
    ):
        raise ValueError("Invalid gradients, base margins or state norms")
    for data, shape in (
        (prior["basis"], (8, 4, jac.shape[1])),
        (prior["scores"], (3, 2, 3, 64)),
        (source["step"], (2, 64, 4)),
        (arrays["moves"], (2, 5, 64, 4)),
        (arrays["scores"], (2, 5, 64)),
    ):
        if (
            data.shape != shape
            or data.dtype != np.float64
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid frozen writer inputs or orientation outputs")


def _rescale(vector, size):
    length = np.linalg.norm(vector)
    if length == 0:
        if size > 0:
            raise ValueError("A nonzero displacement needs a defined direction")
        return np.zeros_like(vector)
    return vector * (size / length)


def verify(raw, group, prior, source, arrays):
    """Restore hidden vectors before changing direction, length or computing scores."""
    group = np.asarray(group)
    _validate(raw, group, prior, source, arrays)
    jac, base, norm = (raw[key].astype(np.float64) for key in ("pre", "base", "norm"))
    budget = 0.05 * norm
    for frame in prior["basis"]:
        np.testing.assert_allclose(frame @ frame.T, np.eye(4), atol=1e-9, rtol=0)

    scores = np.empty((2, 5, 64))
    max_move = max_norm = 0.0
    for mode, rows in enumerate(source["step"]):
        for i in range(64):
            frame = prior["basis"][group[i]]
            own, other = rows[[i, i ^ 1]] @ frame
            size, peer = np.linalg.norm(own), np.linalg.norm(other)
            if size > budget[i] + 1e-9:
                raise ValueError("Original displacement exceeds the stored budget")
            mean_size = min((size + peer) / 2, budget[i])
            swapped_size = min(peer, budget[i])
            target = np.array([size, size, size, mean_size, swapped_size])
            expected = np.stack(
                (
                    own,
                    _rescale((own + other) / 2, size),
                    _rescale(other, size),
                    _rescale(own, mean_size),
                    _rescale(own, swapped_size),
                )
            )
            captured = arrays["moves"][mode, :, i] @ frame
            lengths = np.linalg.norm(captured, axis=1)
            if (lengths > budget[i] + 1e-9).any():
                raise ValueError("Direction control exceeds the row budget")
            max_move = max(max_move, np.linalg.norm(captured - expected, axis=1).max())
            max_norm = max(max_norm, abs(lengths - target).max())
            scores[mode, :, i] = base[i] + expected @ jac[i]

    if max_move > 1e-9 or max_norm > 1e-9:
        raise ValueError("Incorrect hidden displacement or length")
    original = prior["scores"][2, :, 2]
    np.testing.assert_allclose(scores[:, 0], original, atol=1e-9, rtol=0)
    np.testing.assert_allclose(scores, arrays["scores"], atol=1e-9, rtol=0)
    return {
        "reproduced": True,
        "maxScoreError": float(abs(scores - arrays["scores"]).max()),
        "maxMoveError": float(max_move),
        "maxNormError": float(max_norm),
    }
