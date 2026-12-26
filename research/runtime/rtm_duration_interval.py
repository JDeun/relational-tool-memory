"""A Brier trust region conditional on two plausible success probabilities."""

import numpy as np


class DurationInterval:
    def __init__(self, first, estimates):
        if not (
            first.ndim == 1
            and estimates.shape == (2, len(first))
            and all(
                v.dtype.kind == "f" and ((v >= 0) & (v <= 1)).all()
                for v in (first, estimates)
            )
        ):
            raise ValueError("Expected two probabilities per first forecast")
        self.first = first
        self.low, self.high = np.sort(estimates, axis=0)
        self.minimax = np.clip(first, self.low, self.high)
        other = np.clip(2 * self.minimax - first, 0, 1)
        self.left = np.minimum(first, other)
        self.right = np.maximum(first, other)

    def validate(self, x):
        if x.shape[-1:] != self.first.shape or not ((x >= 0) & (x <= 1)).all():
            raise ValueError("Unaligned or invalid probabilities")

    def project(self, x):
        self.validate(x)
        return np.clip(x, self.left, self.right)

    def minimum_gain(self, x):
        self.validate(x)
        delta = x - self.first
        endpoint = np.where(delta >= 0, self.low, self.high)
        return delta * (2 * (endpoint - self.first) - delta)
