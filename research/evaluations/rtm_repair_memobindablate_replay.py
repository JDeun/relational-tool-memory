"""Independent numerical reconstruction of R8302 and the two R8296 baselines."""

import numpy as np
from rtm_repair_memobindroles_replay import _unit


def _linear(x, y, q):
    """Ridge by thin SVD, without constructing a Gram matrix."""
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    targets = y.reshape(len(x), -1)
    weights = (s / (s**2 + 0.01))[:, None] * (u.T @ targets)
    scores = (q @ vt.T) @ weights
    return scores.reshape(len(q), *y.shape[1:])


def _quadratic(x, y, q):
    # The inner product between vectorized outer products is the squared
    # inner product. Solve spectrally to avoid materializing width² features.
    kernel = np.square(x @ x.T)
    values, vectors = np.linalg.eigh(kernel)
    dual = vectors @ ((vectors.T @ y) / (values + 0.01))
    return np.square(q @ x.T) @ dual


def _match(name, actual, expected):
    value = np.asarray(actual)
    if (
        value.shape != expected.shape
        or value.dtype.kind != "f"
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Invalid scores for {name}")
    np.testing.assert_allclose(value, expected, atol=1e-9, rtol=0, err_msg=name)
    np.testing.assert_array_equal(np.sign(value), np.sign(expected), err_msg=name)


def check(train, labels, test, train_lang, test_lang, observed, suffix, end):
    """Verify both single-vector baselines and all four raw clause contrasts."""
    labels = np.asarray(labels)
    if (
        labels.shape != (512, 2)
        or labels.dtype.kind != "i"
        or not np.isin(labels, (-1, 1)).all()
    ):
        raise ValueError("Expected two signed binary role labels per training row")
    src, dest = map(np.asarray, (train_lang, test_lang))
    for lang in (src, dest):
        if (
            lang.shape != (512,)
            or lang.dtype.kind not in "iu"
            or not np.isin(lang, (0, 1)).all()
        ):
            raise ValueError("Expected binary language indices")
    if not (src == 0).any() or not (src == 1).any():
        raise ValueError("Cannot fit both language controls")
    query = np.asarray(train["Query"])
    if query.ndim != 2 or query.shape[1] == 0:
        raise ValueError("Expected a matrix of training queries")
    width = query.shape[1]

    def extract(rows):
        mean = _unit(rows["Mean"], (512, 2, width))
        last = _unit(rows["End"], (512, 2, width))
        query = _unit(rows["Query"], (512, width))
        return mean[:, 0] - mean[:, 1], last[:, 0] - last[:, 1], query, last[:, 1]

    x, ends, train_query, train_last = extract(train)
    q, held_ends, test_query, test_last = extract(test)
    allowed = np.where(labels[:, 0] == labels[:, 1], 1.0, -1.0)
    for name, saved, fit, held in (
        ("suffix", suffix, train_query, test_query),
        ("last token", end, train_last, test_last),
    ):
        center = fit.mean(axis=0)
        _match(name, saved, _linear(fit - center, allowed, held - center))

    separate = np.empty_like(labels, dtype=np.float64)
    for lang in (0, 1):
        ix = np.flatnonzero(src == lang)
        selected = np.flatnonzero(dest == lang)
        separate[selected] = _linear(x[ix], labels[ix], q[selected])
    rebuilt = {
        "end": _linear(ends, labels, held_ends),
        "linear": _linear(x, allowed, q),
        "quadratic": _quadratic(x, allowed, q),
        "separate": separate,
    }
    for name, scores in rebuilt.items():
        _match(name, observed[name], scores)
    return rebuilt
