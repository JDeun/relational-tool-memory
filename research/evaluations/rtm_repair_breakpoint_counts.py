"""R7320. Tally each initial orientation separately, including inspection costs."""

import numpy as np


def _branches(mass):
    """Joint calibration and error law before choosing which input to check."""
    mass = np.asarray(mass, dtype=np.float64)
    if (
        mass.shape != (5, 5, 17)
        or not (mass >= 0).all()
        or not np.allclose(mass.sum(-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid calibration count distribution")
    weights = np.zeros((17, 2, 2))
    for level, counts in enumerate(mass[0]):
        repeat = level / 4
        for first, p in enumerate((0.8, 0.2)):
            for second, q in enumerate((0.8, 0.2)):
                conditional = repeat * (first == second) + (1 - repeat) * q
                weights[:, first, second] += counts * (p * conditional / 5)
    return weights


def _conditionals(state, calls, mass):
    shape = (7, 17, 4, 2, 2, 2, 16)
    if (
        state.shape != shape
        or calls.shape != shape
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
        or not np.isin(calls, range(3)).all()
    ):
        raise ValueError(
            "Expected four final orientations and up to two calls per slot"
        )
    # Keep the four starting orientations separate throughout. Each receives
    # a full unit of probability, split equally between starting inputs.
    weights = _branches(mass)
    prob = np.zeros((7, 4, 16, 4))
    cost = np.full((7, 4), 32.0)
    states = np.eye(4)
    for k, v, b, t in np.ndindex(17, 2, 2, 2):
        w = weights[k, b, t] / 2
        prob += w * states[state[:, k, :, v, b, t]]
        cost += w * calls[:, k, :, v, b, t].sum(-1)
    return prob, cost


def reduce_votes(index, f, mass):
    """Return expected ticket credit, calls, and clean final probability by start."""
    index, raw = np.asarray(index), np.asarray(f["raw"])
    if (
        index.shape != (7, 128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[..., 0], range(8)).all()
        or not np.isin(index[..., 1:], (0, 1)).all()
        or raw.shape != (7, 2, 4, 128, 85)
        or not np.isin(raw, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid ticket index or vote bank")
    slot = 2 * index[..., 0] + index[..., 1]
    if not (np.sort(slot, axis=1) == np.repeat(np.arange(16), 8)).all():
        raise ValueError("Expected eight tickets per slot")
    prob, cost = _conditionals(np.asarray(f["state"]), np.asarray(f["calls"]), mass)
    correct = np.where(index[..., 2] == 0, 1, -1)[:, None, None, :, None]
    credit = np.where(raw == 0, 0.5, raw == correct)
    untouched = credit.mean(3).swapaxes(1, 2)
    # The eight tickets sharing a slot all use the same inspection decision.
    sorted_credit = np.take_along_axis(
        credit, np.argsort(slot, axis=1)[:, None, None, :, None], axis=3
    )
    by_slot = sorted_credit.reshape(7, 2, 4, 16, 8, 85).mean(4)
    inspected = np.einsum("pwso,pmosr->pwmr", prob, by_slot) / 16
    return {
        "accuracy": np.stack((untouched, inspected), axis=2),
        "cost": cost,
        "repaired": prob[..., 0].mean(-1),
    }
