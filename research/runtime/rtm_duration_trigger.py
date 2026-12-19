"""Restrict a memory correction only after observing new evidence."""

import numpy as np


def after_check(phase):
    if (
        phase.ndim != 2
        or phase.shape[1] != 3
        or not (((phase == 0) | (phase == 1)).all() and (phase.sum(1) == 1).all())
    ):
        raise ValueError("Expected one observed phase per request")
    return phase[:, 0] == 0


def gate(phase, before, after):
    if before.shape != after.shape or before.shape[-1:] != (len(phase),):
        raise ValueError("Mismatched forecasts")
    return np.where(after_check(phase), after, before)
