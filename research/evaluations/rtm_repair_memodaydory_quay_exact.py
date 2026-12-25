"""Independent exact QUAY check via two joint laws of evidence and target.

The true law marginalizes orientation, noisy link observations and semantic
role. The fitted law uses the policy's own lane probability and parameters.
Neither side reads a panel or calls the worker's forecasting routines.
"""

from fractions import Fraction
from itertools import product


def _weights(prob):
    """Bernoulli masses with one common denominator, zero outcome first."""
    if type(prob) not in (Fraction, int) or not 0 <= prob <= 1:
        raise ValueError("Expected an exact probability in [0, 1]")
    return prob.denominator - prob.numerator, prob.numerator


def _actual_lane(count, role):
    # The two orientations have equal prior mass. Each independent link error
    # has weights (3, 1). Condition on the count by retaining matching histories.
    roles = _weights(role)
    votes = (3, 1)
    mass = [0, 0]
    for orientation, a, b, c, r in product((0, 1), repeat=5):
        positives = (orientation ^ a) + (orientation ^ b) + (orientation ^ c)
        if positives == count:
            mass[orientation ^ r] += votes[a] * votes[b] * votes[c] * roles[r]
    return Fraction(mass[1], sum(mass))


def _joint(effects, lane, error, k, anchor):
    """Enumerate (lane, left effect, right effect, probe error) as integers."""
    if type(effects) not in (list, tuple) or len(effects) != 2:
        raise ValueError("Expected a pair of effect probabilities")
    use, left, right, flip = map(_weights, (lane, *effects, error))
    cells = [[0, 0], [0, 0]]
    for which, x, y, noise in product((0, 1), repeat=4):
        outcome = (x, y)
        observation = outcome[k] ^ noise
        target = anchor ^ outcome[which]
        cells[observation][target] += use[which] * left[x] * right[y] * flip[noise]
    total = sum(map(sum, cells))
    return tuple(tuple(Fraction(n, total) for n in row) for row in cells)


def enumerate_scores(m, count, role, k, p, estimate, error, anchor):
    """Score a fixed action and its fitted decision rule under both laws.

    count is the number of orientation-positive links out of three. role is
    the chance of semantic role 1 independently of orientation. The worker
    uses p instead of the true probability of requesting lane 1.
    """
    if type(count) is not int or not 0 <= count <= 3:
        raise ValueError("Expected an integer count from zero to three")
    if any(type(bit) is not int or bit not in (0, 1) for bit in (k, anchor)):
        raise ValueError("Expected binary action and anchor")
    lane = _actual_lane(count, role)
    actual = _joint(m, lane, Fraction(1, 5), k, anchor)
    fitted = _joint(estimate, p, error, k, anchor)
    accuracy = brier = fit_accuracy = Fraction(0)
    for truth, belief in zip(actual, fitted, strict=True):
        # Both observations are possible under the true probe noise.
        evidence = sum(belief)
        if not evidence:
            raise ValueError("An observable probe result has zero estimated likelihood")
        forecast = belief[1] / evidence
        decision = int(forecast > Fraction(1, 2))
        accuracy += truth[decision]
        fit_accuracy += belief[decision]
        for target, mass in enumerate(truth):
            brier += mass * (forecast - target) ** 2
    return {
        "accuracy": accuracy,
        "brier": brier,
        "actualLane": lane,
        "fitAccuracy": fit_accuracy,
    }
