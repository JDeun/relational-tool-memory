"""R7257. Independent direct readers from neutral middle and late markers."""

import numpy as np
from rtm_repair_queryshift_check import rebuild

_GAINS = (0, 0.5, 1, 2, 4, 8, 16, 32, 64)
_EPS = 1e-12


def _episodes(support, queries, signs, variant, strength):
    """Re-read the late endpoints for three alternate late query positions."""
    x = queries.astype(np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Invalid late query length")
    unit = x / norm
    rows = np.arange(len(signs))
    coords = []
    for v in (0, 1):
        pair = variant == v
        pos = support[rows, np.argmax(pair & (signs > 0), axis=1)]
        neg = support[rows, np.argmax(pair & (signs < 0), axis=1)]
        direction = (pos - neg) / 2
        length = (direction**2).sum(-1)
        numerator = ((unit - (pos + neg) / 2) * direction).sum(-1)
        projection = np.divide(
            numerator, length, out=np.zeros_like(numerator), where=length > _EPS
        )
        coords.append(projection.clip(-1, 1))
    a, b = coords
    agree = ((a > _EPS) & (b > _EPS)) | ((a < -_EPS) & (b < -_EPS))
    gated = np.where(agree, (a + b) / 2, 0) * (1 - abs(strength))
    return (gated[:, ::2] - gated[:, 1::2]) / 2


def external(middle, tail, labels, variant, d, axis, neutral):
    """Return ternary votes for 4 memory states, 3 × 81 controls and 128 tickets."""
    middle, tail, labels, variant, d, neutral = map(
        np.asarray, (middle, tail, labels, variant, d, neutral)
    )
    if (
        middle.ndim != 4
        or middle.shape[:3] != (128, 2, 5)
        or middle.shape[-1] == 0
        or tail.shape != middle.shape
        or middle.dtype != np.float32
        or tail.dtype != np.float32
        or labels.shape != (4, 128, 2, 4)
        or not np.array_equal(labels[:, :, 0], -labels[:, :, 1])
        or variant.shape != (128, 4)
        or d.shape != (4, 128)
        or d.dtype.kind not in "iuf"
        or neutral.shape != (128, 2, 2)
        or neutral.dtype.kind not in "iuf"
        or not np.isfinite(neutral).all()
    ):
        raise ValueError("Expected paired neutral captures and four signed states")
    early = middle.reshape(256, 5, -1)
    late = tail.reshape(256, 5, -1)
    pair = np.repeat(variant, 2, axis=0)
    source = early[:, 4].astype(float)
    target = late[:, 4].astype(float)
    initial_length = np.linalg.norm(source, axis=1, keepdims=True)
    final_length = np.linalg.norm(target, axis=1, keepdims=True)
    support = late[:, :4].astype(float)
    norms = np.linalg.norm(support, axis=-1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Cannot normalize a zero marker")
    support /= norms
    logits = neutral.astype(float)
    margin = logits[..., 0] - logits[..., 1]
    off = margin[:, 0] - margin[:, 1]
    out = np.empty((4, 243, 128), dtype=np.int8)
    for state in range(4):
        signs = labels[state].reshape(256, 4)
        relation = d[state].astype(float)
        strength = (relation[:, None] * np.array([1, -1])).ravel()
        shifted, _ = rebuild(late, signs, pair, strength, axis, 1)
        moved, _ = rebuild(early, signs, pair, strength, axis, 1)
        # Transfer only the actual FP32 displacement in units of the original
        # query length. The late query is also rounded before it is read.
        relative = (moved.astype(float) - source) / initial_length
        carried = (target + relative * final_length).astype(np.float32)
        queries = np.stack((late[:, 4], shifted, carried))
        episodes = _episodes(support, queries, signs, pair, strength)
        scores = np.stack(
            [
                off + g * relation + h * e
                for e in episodes
                for g in _GAINS
                for h in _GAINS
            ]
        )
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite direct scores")
        out[state] = (scores > _EPS).astype(np.int8) - (scores < -_EPS).astype(np.int8)
    return out
