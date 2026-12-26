"""Use predictive support from subsequent observations to pause or restore a read."""

import numpy as np


def log_answer(probability, onset, duration):
    """Log probability of the received bit under four equally weighted priors.

    probability is its probability for long duration with the old onset.
    Evidence arrays carry likelihood ratios with one and two replies observed.
    Only provide rows where the additional verification has already arrived.
    """
    q = np.asarray(probability, dtype=np.float64)
    if onset.shape != (2, 2, *q.shape) or duration.shape != (2, *q.shape):
        raise ValueError("Unaligned evidence")
    if not (
        (q > 0).all()
        and (q <= 1).all()
        and np.isfinite(onset).all()
        and np.isfinite(duration).all()
    ):
        raise ValueError("Impossible or missing observation")
    zero = np.zeros_like(duration)
    logits = np.stack([zero, onset[0], duration, duration + onset[1]])
    total = np.logaddexp.reduce(logits, axis=0)
    result = np.log(q) + (total[1] - total[0])
    if not (np.isfinite(result).all() and (result <= 1e-10).all()):
        raise ValueError("Impossible mixture probability")
    return result


class SupportTrace:
    """A synchronous stream with all rows starting at their own confirmation time."""

    def __init__(self, initial):
        self.initial = np.array(initial, dtype=np.float64, copy=True)
        if not (np.isfinite(self.initial).all() and (self.initial <= 1e-10).all()):
            raise ValueError("Invalid initial log probability")
        self.suspended = np.zeros_like(self.initial, dtype=bool)
        self.ever = self.suspended.copy()
        self.last = np.zeros_like(self.initial, dtype=np.int8)

    def observe(self, current):
        current = np.asarray(current, dtype=np.float64)
        if current.shape != self.initial.shape or not (
            np.isfinite(current).all() and (current <= 1e-10).all()
        ):
            raise ValueError("Invalid current log probability")
        support = current - self.initial
        sign = np.where(support > 1e-12, 1, np.where(support < -1e-12, -1, 0)).astype(
            np.int8
        )
        self.suspended = (self.suspended | ((sign < 0) & (self.last < 0))) & ~(
            (sign > 0) & (self.last > 0)
        )
        self.ever = self.ever | self.suspended
        self.last = sign
        return support, self.suspended.copy(), self.ever.copy(), sign < 0
