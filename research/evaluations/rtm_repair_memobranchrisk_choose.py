"""R8251. Choose each reader's path before observing any evaluation labels."""

from fractions import Fraction

import numpy as np
from rtm_repair_memofreshaudit_weights import _joint


def _first_best(values):
    return (values.max(axis=-1, keepdims=True) - values <= 1e-12).argmax(-1)


def choose(scores, states, choice, table):
    """Condition on each possible report, maximizing seven-answer joint success."""
    scores, states, choice, table = map(np.asarray, (scores, states, choice, table))
    if (
        scores.shape != (2, 128, 2, 8, 8, 8)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
        or not np.array_equal(scores[:, :, 0, :, 7], scores[:, :, 1, :, 7])
    ):
        raise ValueError("Expected finite candidate scores and reply-invariant noCheck")
    if (
        states.shape != (2, 128, 8)
        or states.dtype.kind not in "iu"
        or not (np.sort(states, axis=-1) == np.arange(8)).all()
        or choice.shape != (2, 128)
        or choice.dtype.kind not in "iu"
        or not ((choice >= 0) & (choice < 8)).all()
    ):
        raise ValueError("Expected a state permutation and one diagnostic per wording")
    if table.shape != (2, 128, 3, 8, 26) or table.dtype.kind != "b":
        raise ValueError("Expected boolean decisions for three paths and 26 readers")

    probe = states == choice[..., None]
    raw = scores[:, :, 0, :, 7][probe].reshape(2, 128, 8).astype(np.float64)
    with np.errstate(over="ignore"):
        prior = np.exp(raw - raw.max(-1, keepdims=True))
    prior /= prior.sum(-1, keepdims=True)

    q, main, partner = ((states & bit) != 0 for bit in (4, 2, 1))
    axes = np.stack((q, main, partner, main == partner), axis=-1)
    outcome = np.stack((~axes, axes), axis=-1).reshape(2, 128, 8, 8)
    predicted = outcome[probe].reshape(2, 128, 8)
    # A branch that matches no complete rule on the seven rows has zero utility.
    matches = (
        (table[..., None] == outcome[:, :, None, :, None, :])
        | probe[:, :, None, :, None, None]
    ).all(axis=3)

    mass = np.empty((2, 4, 2, 2), np.float64)
    route = np.empty((2, 2, 128, 4, 2, 2, 26), np.uint8)
    rule = np.empty(route.shape[:-1], np.uint8)
    for env, switch in enumerate((Fraction(1, 50), Fraction(1, 2))):
        for old, fresh in np.ndindex(4, 2):
            right, wrong = _joint(3, old, fresh, switch)
            mass[env, old, fresh] = (wrong, right)
            for report in (0, 1):
                likelihood = np.where(predicted == report, float(right), float(wrong))
                posterior = prior * likelihood
                posterior /= posterior.sum(-1, keepdims=True)
                rule[env, :, :, old, fresh, report] = _first_best(posterior)
                utility = np.einsum("mwbrk,mwk->mwrb", matches, posterior)
                order = np.array((0, 1 + report, 2 - report), np.uint8)
                route[env, :, :, old, fresh, report] = order[
                    _first_best(utility[..., order])
                ]
    return {
        "prior": prior,
        "outcome": outcome,
        "mass": mass,
        "route": route,
        "mapRule": rule,
    }
