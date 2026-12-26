"""Exact single-call decisions from the joint law of four latent bits."""

from fractions import Fraction
from itertools import product

_ACTIONS = ("skip", "effect0", "effect1", "orientation", "role")


def _weights(p):
    """Integer masses of zero and one, including deterministic endpoints."""
    if type(p) not in (Fraction, int) or not 0 <= p <= 1:
        raise ValueError("Expected a rational probability in [0, 1]")
    return p.denominator - p.numerator, p.numerator


def _score(observations, total, baseline):
    hits = deferred = flipped = 0
    loss = Fraction(0)
    for zeros, ones in observations:
        count = zeros + ones
        if not count:
            continue
        posterior = Fraction(ones, count)
        prediction = int(posterior > Fraction(1, 2))
        hits += ones if prediction else zeros
        loss += zeros * posterior**2 + ones * (1 - posterior) ** 2
        if Fraction(1, 4) <= posterior <= Fraction(3, 4):
            deferred += count
        if prediction != baseline:
            flipped += count
    return {
        "accuracy": Fraction(hits, total),
        "brier": loss / total,
        "defer": Fraction(deferred, total),
        "flip": Fraction(flipped, total),
    }


def brute(m, h, r, error=Fraction(1, 5)):
    """Enumerate the optional noisy measurement of E0, E1, O, or R.

    The target is E0 when O equals R and E1 otherwise. Each action is a
    separate experiment with one observation. The skip action pools all
    states into a single uninformative observation. Decisions use the full
    conditional law of the target given only that action's observation.
    """
    if type(m) not in (tuple, list) or len(m) != 2:
        raise ValueError("Expected two effect probabilities")
    left, right, orientation, role, noise = map(_weights, (*m, h, r, error))
    # For each action the table has observation rows and target columns.
    tables = {arm: [[0, 0], [0, 0]] for arm in _ACTIONS}
    for a, b, o, s, n in product((0, 1), repeat=5):
        mass = left[a] * right[b] * orientation[o] * role[s] * noise[n]
        target = (a, b)[o ^ s]
        observations = (0, a ^ n, b ^ n, o ^ n, s ^ n)
        for arm, z in zip(_ACTIONS, observations, strict=True):
            tables[arm][z][target] += mass
    zeros, ones = tables["skip"][0]
    baseline = int(ones > zeros)
    return {arm: _score(table, zeros + ones, baseline) for arm, table in tables.items()}
