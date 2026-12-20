"""R5680. Exact Brier and one-check costs for four conflicting source pairs."""

import numpy as np
from rtm_carry_online_budget_confirmation_source_binding_policy import FLIP

FIELDS = ("brier", "inspect", "after", "total")
PRICES = (0.03, 0.16)
# Equal mixture of Binomial(4, 1/4) and its reflection about j=2.
WEIGHTS = np.array([41, 60, 54, 60, 41], dtype=np.float64) / 256
WEIGHTS.setflags(write=False)


def controls(reference):
    """Return vote fractions and oracle P(Y=1) for each j and reference case."""
    ref = np.asarray(reference)
    if (
        ref.shape != (32,)
        or ref.dtype.kind not in "iu"
        or not ((ref == 0) | (ref == 1)).all()
    ):
        raise ValueError(
            "Expected 32 binary integer values of C0 XOR reference relation"
        )
    # If the reference predicts 0, the j dissenting pairs predict 1.
    dissent = np.arange(5)[:, None]
    ones = np.where(ref, 4 - dissent, dissent)
    likelihood_one = 3.0**ones
    likelihood_zero = 3.0 ** (4 - ones)
    return ones / 4.0, likelihood_one / (likelihood_one + likelihood_zero)


def _decision(p, prices):
    """Use only the forecast to choose and update after a noisy target bit."""
    mass0 = FLIP * p + (1 - FLIP) * (1 - p)
    mass1 = (1 - FLIP) * p + FLIP * (1 - p)
    post0 = FLIP * p / mass0
    post1 = (1 - FLIP) * p / mass1
    # Variance of the posterior mean under the forecaster's own bit law.
    gain = (p * (1 - p) * (1 - 2 * FLIP)) ** 2 / (mass0 * mass1)
    return gain[..., None] > prices, post0, post1


def score(probability, reference):
    """Return [..., dissent, case, price, field] without averaging over cases.

    At a fixed input the action is deterministic. 'after' is expected loss
    under that action, including unchanged forecasts when no check is made.
    """
    p = np.asarray(probability)
    if (
        p.shape[-2:] != (5, 32)
        or not p.size
        or p.dtype != np.float64
        or not ((0 <= p) & (p <= 1)).all()
    ):
        raise ValueError(
            "Expected FP64 probabilities ending in five counts and 32 cases"
        )
    prices = np.asarray(PRICES)
    inspect, post0, post1 = _decision(p, prices)
    _, truth = controls(reference)
    before = (1 - truth) * p**2 + truth * (1 - p) ** 2
    loss0 = (1 - FLIP) * post0**2 + FLIP * post1**2
    loss1 = FLIP * (1 - post0) ** 2 + (1 - FLIP) * (1 - post1) ** 2
    checked = (1 - truth) * loss0 + truth * loss1
    after = np.where(inspect, checked[..., None], before[..., None])
    return np.stack(
        (
            np.broadcast_to(before[..., None], after.shape),
            inspect,
            after,
            after + prices * inspect,
        ),
        axis=-1,
    )
