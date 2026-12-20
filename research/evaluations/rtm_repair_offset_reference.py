"""Independent NumPy controls for notice offsets and past operation changes."""

import numpy as np


def _margin(logits):
    difference = logits[..., 0] - logits[..., 1]
    return (difference[..., 0] - difference[..., 1]) / 2


def features(current, anchors, raw, scores):
    """Return six float64 predictors per notice and memory channel."""
    current, anchors, raw, scores = (
        np.asarray(x, dtype=np.float64) for x in (current, anchors, raw, scores)
    )
    if current.ndim != 3 or current.shape[1] != 2 or not current.shape[2]:
        raise ValueError("expected a pair of current MLP inputs per notice")
    n, _, width = current.shape
    if anchors.shape != (n, 2, 2, 2, width):
        raise ValueError("invalid anchor shape")
    if raw.shape != (n, 2, 2) or scores.shape != (n, 2, 2, 2, 2):
        raise ValueError("invalid paired logits")
    if not all(np.isfinite(x).all() for x in (current, anchors, raw, scores)):
        raise ValueError("nonfinite features")

    prior = _margin(scores)
    bias = prior.mean(axis=-1)
    gap = (prior[..., 0] - prior[..., 1]) / 2
    now = np.broadcast_to(_margin(raw)[:, None], bias.shape)

    points = anchors.mean(axis=3)
    direction = points[:, :, 0] - points[:, :, 1]
    centered = current.mean(axis=1)[:, None] - points.mean(axis=2)
    length = np.sum(direction**2, axis=-1)
    dot = np.sum(centered * direction, axis=-1)
    relative = np.divide(2 * dot, length, out=np.zeros_like(dot), where=length > 0)
    return np.stack(
        (now, bias, gap, np.tanh(relative), now * gap, np.ones_like(now)), axis=-1
    )


def linkage(history, cases):
    """Recover channel signs from observed before/after receipts for both topics."""
    history, cases = np.asarray(history), np.asarray(cases)
    if history.ndim != 6 or history.shape[1:] != (2, 2, 9, 2, 3):
        raise ValueError("invalid intervention history")
    if (
        cases.shape != (4, 2)
        or cases.dtype.kind not in "biu"
        or not np.isin(cases, (0, 1)).all()
        or len(np.unique(cases, axis=0)) != 4
    ):
        raise ValueError("expected all four binary linkage pairs")
    signs = np.empty((len(history), 4, 2), dtype=np.int64)
    changed = history[..., 1] != history[..., 2]
    for channel, trials in enumerate((slice(0, 1), slice(1, 9))):
        counts = np.count_nonzero(changed[..., trials, :], axis=-2)
        direction = np.sign(counts[..., 0] - counts[..., 1])
        if np.any(direction == 0) or np.any(direction[..., 0] != -direction[..., 1]):
            raise ValueError("expected unique opposite winners for both topics")
        signs[..., channel] = direction[:, cases[:, channel].astype(int), 0]
    return signs
