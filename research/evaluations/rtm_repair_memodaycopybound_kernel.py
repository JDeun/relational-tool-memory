"""Bounded prior and conditional update after an eight-query transcript."""

from functools import lru_cache

import numpy as np
from rtm_repair_memodaycopyprior_kernel import classify, components, history_weight


@lru_cache(maxsize=8192)
def posterior(counts, d, step):
    if step not in range(33):
        raise ValueError("Weight outside grid")
    t = 0.5 + (history_weight(d) - 0.5) * (step / 64)
    a, b = components(counts, 1 / 8)
    c, e = components(counts, 7 / 8)
    return ((1 - t) * a + t * c) / ((1 - t) * b + t * e)


def candidate(history, old, site, copy, reply, step):
    if history.shape != (32, 2) or len(site) != 8:
        raise ValueError("Expected complete history and transcript")
    changes = int(np.count_nonzero(history[:, 0] != history[:, 1]))
    group = classify(old, site, copy, reply)
    prob = posterior(tuple(np.bincount(group, minlength=6).tolist()), changes, step)[
        group
    ]
    prob[np.abs(prob - 0.5) < 1e-14] = 0.5
    return prob
