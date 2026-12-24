"""Independent, outcome-free audit of the 24-of-32 Dory answering rules."""

import numpy as np


def _permutations(seed, n):
    rng = np.random.default_rng(seed)
    rows = np.tile(np.arange(32, dtype=np.int64), (n, 1))
    for row in rows:
        rng.shuffle(row)
    return rows[:, None, None, None, :]


def _boundary(kept, key, priority):
    """The worst accepted tuple must strictly beat the best rejected one."""
    if not (kept.sum(-1) == 24).all():
        raise ValueError("Expected exactly 24 retained sites")
    floor = np.where(kept, key, np.inf).min(-1, keepdims=True)
    ceiling = np.where(kept, -np.inf, key).max(-1, keepdims=True)
    if (ceiling > floor).any():
        raise ValueError("Retained a lower-ranked site")
    if (ceiling == floor).any():
        low = np.where(kept & (key == floor), priority, 32).min(-1, keepdims=True)
        high = np.where(~kept & (key == ceiling), priority, -1).max(-1, keepdims=True)
        if ((ceiling == floor) & (high >= low)).any():
            raise ValueError("Tie broken against the registered priority")


def verify(banks, scores, frozen):
    """Check all orientations, worlds, phases and arms without joining any truth."""
    old, prob = banks["old"], banks["prob"]
    index, pred, keep = (frozen[k] for k in ("index", "pred", "keep"))
    n = len(old)
    shape = (7, n, 3, 2, 4, 2, 32)
    if (
        not n
        or old.shape != (n, 32)
        or old.dtype != np.int8
        or not ((old == -1) | (old == 1)).all()
        or prob.shape != (n, 3, 2, 4, 3, 32)
        or prob.dtype != np.float64
        or scores.shape != (7, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or index.dtype != np.int64
        or pred.shape != shape
        or pred.dtype != np.bool_
        or keep.shape != (5, *shape)
        or keep.dtype != np.bool_
    ):
        raise ValueError("Invalid selective-answering inputs")
    p = prob[..., 0, :]
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid change probability")
    if not np.array_equal(p[..., :2, :], p[..., 2:, :]):
        raise ValueError("Posterior was not restored")
    for x in (pred, keep):
        if not np.array_equal(x[..., :2, :, :], x[..., 2:, :, :]):
            raise ValueError("Correction or retraction failed to restore state")

    sites = _permutations(976404, 1).reshape(32)
    if not np.array_equal(index, sites):
        raise ValueError("Unexpected assignment of question pairs to sites")
    priority = _permutations(976405, n)
    shuffle = _permutations(976406, n)
    prior = old[:, None, None, None, :]
    chosen = np.where(p > 0.5, prior > 0, prior < 0)
    q = np.maximum(p, 1.0 - p)
    placebo = np.take_along_axis(q, shuffle, axis=-1)
    for arm, panel in enumerate(scores):
        a, b = panel.reshape(32, 2)[sites].astype(np.float64).T
        for orientation, second in enumerate((chosen, ~chosen)):
            u, v = np.where(second, b, a), np.where(second, a, b)
            answer = u > 0
            if not np.array_equal(pred[arm, ..., orientation, :], answer):
                raise ValueError("Answer disagrees with the chosen source")
            masks = keep[:, arm, ..., orientation, :]
            if not (masks[0] == (priority >= 8)).all():
                raise ValueError("Unexpected random subset")
            _boundary(masks[1], q, priority)
            _boundary(masks[2], abs(u), priority)
            for mask, trust in zip(masks[3:], (placebo, q), strict=True):
                expected = trust * u + (1.0 - trust) * v
                _boundary(mask, np.where(answer, expected, -expected), priority)
