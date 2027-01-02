"""Exact joint probabilities of reported roles and physical endpoint formats."""

import numpy as np


def _probability(value):
    p = np.asarray(value)
    if p.ndim or p.dtype.kind not in "fiu" or not 0 <= p <= 1:
        raise ValueError("Expected a scalar probability in [0, 1]")
    return float(p)


def weights(switch, error, history_flip=False):
    """Return P(report, state | history, display), indexed as [b, k, display, state].

    Report 1 means the first actor is reported as the sender. Counts are
    0, 2, 4, 6. Displays vary the changed event first within each actor order.
    States are AA, AB, BA, BB with physical sender format first.
    """
    switch, error = _probability(switch), _probability(error)
    history_flip = np.asarray(history_flip)
    if history_flip.ndim or history_flip.dtype.kind != "b":
        raise ValueError("history_flip must be boolean")
    joint = np.zeros((2, 4, 4, 4), dtype=np.float64)
    displays = ((True, True), (True, False), (False, True), (False, False))
    for h, k in enumerate((0, 2, 4, 6)):
        q = (k + 0.5) / 7
        if history_flip:
            q = 1 - q
        for d, (nominal_sender, changed_first) in enumerate(displays):
            for swapped, role_mass in enumerate((1 - switch, switch)):
                sender_first = nominal_sender != bool(swapped)
                sender_changed = changed_first == sender_first
                ba = q if sender_changed else 1 - q
                states = (0.17, 0.70 * (1 - ba), 0.70 * ba, 0.13)
                for wrong, report_mass in enumerate((1 - error, error)):
                    b = int(sender_first) ^ wrong
                    for state, mass in enumerate(states):
                        joint[b, h, d, state] += role_mass * report_mass * mass
    return joint
