"""SPAR training-only tool selection and out-of-sample binary predictions.

The caller retains all returned numeric arrays locally. No validation labels
or evaluation statistics enter this module. Set BLAS thread counts before
starting Python if importing NumPy before this module.
"""

import os
from contextlib import nullcontext

for _key in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_key] = "1"

import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

LOCATIONS = ("embed", "layer0", "layer2", "layer4", "layer5")
TASKS = ("change", "active", "needs", "direction")
ARMS = (*LOCATIONS, "selected", "all", "lexical", "always", "first", "second")
MODELS = (*LOCATIONS, "all", "lexical")
TOOLS = 8
RIDGE = 0.1


def _bits(value, expected):
    data = np.asarray(value)
    if (
        data.shape != expected
        or data.dtype.kind not in "iub"
        or not np.isin(data, (0, 1)).all()
    ):
        raise ValueError("Unexpected binary training table")
    return data.astype(np.int64)


def _labels(train, n):
    roles = _bits(train["roles"], (n, 3))
    calls = _bits(train["calls"], (n, 2, 3))
    responses = calls[:, :, 1:] != calls[:, :, :1]
    if not (responses.sum(axis=2) == 1).all():
        raise ValueError("Each epoch requires exactly one effective intervention")
    shared = responses[:, :, 0]
    change = shared[:, 0] != shared[:, 1]
    return np.column_stack((change, roles)).T


def _grams(features, active):
    """Return three training and four cross kernels for one source."""
    x = np.array(features, dtype=np.float64, copy=True, order="C")
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all():
        raise ValueError("Nonfinite features")
    x /= np.where(norm > 0, norm, 1.0)
    n = len(active)
    notice = np.ascontiguousarray(x[:, 0])
    contrast = (x[:, 2] - x[:, 1]) / 2
    chosen = x[np.arange(n), 1 + active]
    train = np.stack([u @ u.T for u in (notice[:n], contrast[:n], chosen)])
    test = np.stack(
        [
            notice[n:] @ notice[:n].T,
            contrast[n:] @ contrast[:n].T,
            x[n:, 1] @ chosen.T,
            x[n:, 2] @ chosen.T,
        ]
    )
    return train, test


def _solve(k, labels):
    return np.linalg.solve(k + RIDGE * np.eye(len(k)), labels.T).T


def _learn(grams, y, hits):
    """Share the last Gram, using the true clause only on training rows."""
    train, test = grams
    alpha = np.empty_like(y)
    for gram, tasks in zip(train, (slice(0, 1), slice(1, 2), slice(2, 4)), strict=True):
        alpha[tasks] = _solve(gram, y[tasks])
        if hits is None:
            continue
        tool_ids = np.arange(len(gram)) // (len(gram) // TOOLS)
        for tool in range(TOOLS):
            held = tool_ids == tool
            keep = ~held
            a = _solve(gram[np.ix_(keep, keep)], y[tasks, keep])
            pred = a @ gram[np.ix_(keep, held)]
            hits[tasks, tool] = ((pred > 0) == (y[tasks, held] > 0)).sum(axis=1)

    # Produce *both* clause scores before selecting a clause. In particular,
    # the selected active classifier may use a different layer from each head.
    score = np.empty((4, 2, y.shape[1]), dtype=np.float64)
    for t in (0, 1):
        score[t] = test[t] @ alpha[t]
    for clause in (0, 1):
        score[2:, clause] = alpha[2:] @ test[2 + clause].T
    return alpha, score


def _route(candidates, forced=None):
    result = candidates[:, 0].copy()
    if forced is not None:
        result[1] = 2 * forced - 1
    active = (result[1] > 0).astype(np.int64)
    result[2:] = candidates[2:, active, np.arange(len(active))]
    return result


def _fit(text, bag, train):
    n = len(text) // 2
    if not n or n % TOOLS or len(text) != 2 * n or len(bag) != 2 * n:
        raise ValueError("Need two equal splits and eight even training groups")
    labels = _labels(train, n)
    y = 2.0 * labels - 1.0
    hits = np.zeros((4, 5, TOOLS), dtype=np.int64)
    alpha = np.empty((len(MODELS), 4, n), dtype=np.float64)
    candidates = np.empty((len(MODELS), 4, 2, n), dtype=np.float64)
    total = [np.zeros((size, n, n), dtype=np.float64) for size in (3, 4)]
    for i, _name in enumerate(LOCATIONS):
        grams = _grams(text[:, i], labels[1])
        for running, source in zip(total, grams, strict=True):
            running += source
        alpha[i], candidates[i] = _learn(grams, y, hits[:, i])
    for gram in total:
        gram /= len(LOCATIONS)
    alpha[-2], candidates[-2] = _learn(total, y, None)
    alpha[-1], candidates[-1] = _learn(_grams(bag, labels[1]), y, None)

    selected = hits.sum(axis=-1).argmax(axis=1)
    chosen = candidates[selected, np.arange(4)]
    results = {name: _route(candidates[i]) for i, name in enumerate(MODELS)}
    results["selected"] = _route(chosen)
    results["first"] = _route(chosen, 0)
    results["second"] = _route(chosen, 1)
    results["always"] = results["selected"].copy()
    results["always"][0] = -1.0
    scores = np.stack([results[arm] for arm in ARMS])
    if not np.isfinite(scores).all() or not np.isfinite(alpha).all():
        raise ArithmeticError("Nonfinite model")
    predictions = {
        arm: {
            task: "".join("1" if x else "0" for x in row > 0)
            for task, row in zip(TASKS, scores[i], strict=True)
        }
        for i, arm in enumerate(ARMS)
    }
    raw = {
        "cvHits": hits,
        "selected": selected,
        "alpha": alpha,
        "scores": scores,
        "trainLabels": y,
    }
    return predictions, raw


def fit(cache, train):
    """Fit all arms, returning prediction bits and private numeric artifacts."""
    text, bag = np.asarray(cache["text"]), np.asarray(cache["bag"])
    if text.shape != (512, 5, 3, 6144) or bag.shape != (512, 3, 1024):
        raise ValueError("Unexpected SPAR feature layout")
    with (
        threadpool_limits(limits=1, user_api="blas")
        if threadpool_limits
        else nullcontext()
    ):
        return _fit(text, bag, train)
