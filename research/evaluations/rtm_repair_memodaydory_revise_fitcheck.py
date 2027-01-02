"""Independent dual ridge audit for deletions and changed paired responses."""

import numpy as np


def _array(name, a, dtype, shape):
    if (
        not isinstance(a, np.ndarray)
        or a.dtype != dtype
        or a.shape != shape
        or not np.isfinite(a).all()
    ):
        raise ValueError(
            f"Expected finite {name} of shape {shape} and dtype {np.dtype(dtype)}"
        )


def _features(name, data):
    if not isinstance(data, tuple) or len(data) != 2:
        raise ValueError(f"Expected a pair of {name} feature arrays")
    for values, rank in zip(data, (2, 3), strict=True):
        if not isinstance(values, np.ndarray) or values.ndim != rank or not values.size:
            raise ValueError(f"Invalid {name} feature dimensions")
    pair, direction = data
    n = len(pair)
    _array(name, pair, np.float64, pair.shape)
    _array(name, direction, np.float64, (n, 2, direction.shape[-1]))
    return pair, direction.reshape(2 * n, -1)


def _kernel(x, q):
    # The supplied intercept is penalized just like every other coordinate.
    # Solve in observation space, without constructing primal coefficients.
    if not len(x):
        return np.empty((len(q), 0), dtype=np.float64)
    gram = x @ x.T
    gram.flat[:: len(x) + 1] += 1.0
    return np.linalg.solve(gram, (q @ x.T).T).T


def _compare(name, start, recorded, expected):
    actual = recorded[start : start + len(expected)]
    bad = (
        ~np.isfinite(expected)
        | (np.abs(actual - expected) > 2e-6)
        | (np.sign(actual) != np.sign(expected))
        | ((np.abs(actual) >= 0.25) != (np.abs(expected) >= 0.25))
    )
    if bad.any():
        i, *where = np.argwhere(bad)[0].tolist()
        raise ValueError(f"{name} mismatch at variant {start + i}, index {where}")


def _check(start, kernels, labels, z, o):
    # Each column is a variant. The two endpoints stay adjacent after flattening.
    n, _, count = labels.shape
    pair, direction = kernels
    conflict = labels[:, 0] != labels[:, 1]
    rel = pair @ np.where(conflict, 1.0, -1.0)
    ori = direction @ np.where(labels.reshape(2 * n, count), 1.0, -1.0)
    _compare("relation", start, z, rel.T)
    _compare("orientation", start, o, ori.T.reshape(count, -1, 2))


def verify(x, q, yes, group, kind, z, o):
    """Check original, group-deleted and 16 replacement predictions per group.

    Both design tuples include any intercept column. Scores may differ by
    at most 2e-6 for FP32 coefficient rounding. Signs and decisions at the
    inclusive confidence threshold must match exactly.
    """
    pair, direction = _features("training", x)
    test_pair, test_direction = _features("query", q)
    if (
        pair.shape[1] != test_pair.shape[1]
        or direction.shape[1] != test_direction.shape[1]
    ):
        raise ValueError("Training and query feature dimensions differ")
    n, m = len(pair), len(test_pair)
    _array("yes", yes, np.bool_, (n, 2))
    _array("group", group, np.int64, (n,))
    _array("kind", kind, np.int64, (n,))
    if ((kind < 0) | (kind > 1)).any():
        raise ValueError("Kinds must be 0 or 1")
    groups = np.unique(group)
    for g in groups:
        for k in (0, 1):
            translated = yes[(group == g) & (kind == k)]
            if len(translated) != 2 or not np.array_equal(translated[0], translated[1]):
                raise ValueError("Each group needs two matching translations per kind")
    variants = 1 + 17 * len(groups)
    _array("z", z, np.float64, (variants, m))
    _array("o", o, np.float64, (variants, m, 2))

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            full = _kernel(pair, test_pair), _kernel(direction, test_direction)
            _check(0, full, yes[:, :, None], z, o)
            for i, g in enumerate(groups):
                start = 1 + 17 * i
                held = group == g
                deleted = (
                    _kernel(pair[~held], test_pair),
                    _kernel(direction[np.repeat(~held, 2)], test_direction),
                )
                _check(start, deleted, yes[~held, :, None], z, o)
                labels = np.repeat(yes[:, :, None], 16, axis=2)
                shifts = 2 * kind[held, None] + np.arange(2)
                labels[held] = ((np.arange(16) >> shifts[:, :, None]) & 1) != 0
                _check(start + 1, full, labels, z, o)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid dual ridge system") from exc
    return True
