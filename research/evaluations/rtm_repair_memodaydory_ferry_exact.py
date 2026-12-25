"""Exact FERRY risk by summing the sixteen latent outcomes of one action."""

from fractions import Fraction
from itertools import product

_TRUE_ERROR = Fraction(1, 5)
_HALF = Fraction(1, 2)


def _probability(value):
    if type(value) is not Fraction or not 0 <= value <= 1:
        raise ValueError("Expected a Fraction probability in [0, 1]")


def _bernoulli(prob, bit):
    return prob if bit else 1 - prob


def enumerate_scores(m, theta, k, p, estimate, error, anchor):
    """Return exact Brier loss and hit rate under the true independent law.

    m and theta specify the two effect probabilities and the probability
    of requesting lane 1. The policy checks lane k, updates only that lane
    using its own effect estimates and error rate, and mixes with weight p
    on lane 1. A posterior undefined on positive true mass is an error.
    """
    if any(type(bit) is not int or bit not in (0, 1) for bit in (k, anchor)):
        raise ValueError("Expected binary action and anchor")
    for pair in (m, estimate):
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("Expected two lane effect probabilities")
        for prob in pair:
            _probability(prob)
    for prob in (theta, p, error):
        _probability(prob)

    forecasts = []
    for observation in (0, 1):
        joint_zero = (1 - estimate[k]) * _bernoulli(error, observation)
        joint_one = estimate[k] * _bernoulli(error, 1 - observation)
        evidence = joint_zero + joint_one
        # With true noise 1/5, both observations always have positive mass.
        if not evidence:
            raise ValueError("An observable probe result has zero estimated likelihood")
        updated = list(estimate)
        updated[k] = joint_one / evidence
        effect = (1 - p) * updated[0] + p * updated[1]
        forecasts.append(1 - effect if anchor else effect)

    brier = accuracy = Fraction(0)
    for lane, left, right, noise in product((0, 1), repeat=4):
        mass = (
            _bernoulli(theta, lane)
            * _bernoulli(m[0], left)
            * _bernoulli(m[1], right)
            * _bernoulli(_TRUE_ERROR, noise)
        )
        effects = (left, right)
        forecast = forecasts[effects[k] ^ noise]
        target = anchor ^ effects[lane]
        brier += mass * (forecast - target) ** 2
        if int(forecast > _HALF) == target:
            accuracy += mass
    return {"brier": brier, "accuracy": accuracy}
