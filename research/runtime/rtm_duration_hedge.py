"""Choose between reset and memory with scores from completed histories only."""

import numpy as np

from research.runtime.rtm_duration_stream import replay

PRIOR = np.array([0.5, 0.25, 0.25])
EXPERTS = [1, 0, 2]


def predict(r):
    q, scores = replay(r)
    previous = np.zeros_like(scores[EXPERTS])
    previous[..., 1:] = np.cumsum(scores[EXPERTS, ..., :-1], axis=-1)
    logits = previous + np.log(PRIOR).reshape((3,) + (1,) * r.ndim)
    weights = np.exp(logits - np.logaddexp.reduce(logits, axis=0))
    mixed = (q[EXPERTS] * weights).sum(0)
    with np.errstate(divide="ignore"):
        gain = np.logaddexp(np.log1p(-mixed), np.log(mixed) + r) - (
            np.logaddexp(0.0, r) - np.log(2.0)
        )
    return (
        weights,
        np.concatenate([mixed[None], q]),
        np.concatenate([gain[None], scores]),
    )
