"""Predict an unseen report's error rate from eight earlier audit results."""

from itertools import product

import numpy as np

POLICIES = ("filter", "prior", "all", "recent", "weighted", "trust", "skip")
WORLDS = ("stable", "trained", "volatile", "reset", "reversal")
_GOOD, _BAD = 0.02, 0.80
_SWITCH = 0.125


def _history():
    return np.array(list(product((0, 1), repeat=8)), dtype=np.uint8)


def policies():
    """Freeze seven error estimates from ordered histories alone, oldest bit first."""
    history = _history()
    bad = np.full(len(history), 0.5)
    for error in history.T:
        bad_joint = bad * np.where(error, _BAD, 1 - _BAD)
        good_joint = (1 - bad) * np.where(error, _GOOD, 1 - _GOOD)
        posterior = bad_joint / (good_joint + bad_joint)
        # The assumed transition also separates audit eight from report nine.
        bad = _SWITCH + (1 - 2 * _SWITCH) * posterior
    weights = 0.5 ** np.arange(7, -1, -1)
    estimate = np.stack(
        [
            (1 - bad) * _GOOD + bad * _BAD,
            np.full(len(history), 0.41),
            (1 + history.sum(axis=1)) / 10,
            (1 + history[:, -2:].sum(axis=1)) / 4,
            (1 + history @ weights) / (2 + weights.sum()),
            np.zeros(len(history)),
            np.full(len(history), 0.5),
        ]
    )
    return {"history": history, "estimate": estimate}


def worlds():
    """Joint masses of the eight-bit word and report-nine error under each law."""
    history = _history()
    emission = np.array([[1 - _GOOD, _GOOD], [1 - _BAD, _BAD]])
    during = np.array([0, 0.125, 0.30, 0.125, 0.125])
    final = np.array([0, 0.125, 0.30, 0.5, 1])
    state = np.full((len(WORLDS), len(history), 2), 0.5)
    for i, error in enumerate(history.T):
        # Keep the joint probability, including the history likelihood.
        state *= emission[:, error].T
        switch = (final if i == 7 else during)[:, None, None]
        state = state * (1 - switch) + state[:, :, ::-1] * switch
    return {"mass": state @ emission}
