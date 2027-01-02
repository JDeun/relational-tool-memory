"""Exact certificate for an eight-read policy that identifies the common cause."""

from itertools import product
from math import prod

import numpy as np
from rtm_repair_memodaytwincache_exact import best

_ROOT = (0, 0, 0, 0, 0)
_DENOM = 32**16


def _children(state):
    """Each action has two ordered children, agreement then conflict."""
    a, b, c, d, e = state
    yield 0, (a + 1, b, c, d, e), (a, b + 1, c, d, e)
    if a:
        yield 1, (a - 1, b, c + 1, d, e), (a - 1, b, c, d + 1, e)
    if b:
        yield 2, (a, b - 1, c, d + 1, e), (a, b - 1, c, d, e + 1)


def _masses(state):
    """One ordered observation path under both regimes and both error models."""
    # Each distinct site has one change draw and one error draw per read.
    # At most 16 draws occur. Integrate unused draws and retain a common
    # denominator, even when the two replicas share one error.
    draws = 2 * sum(state[:2]) + 3 * sum(state[2:])
    result = []
    for q, e in ((1, 12), (12, 1)):
        same, flip = 32 - q, q
        good = 32 - e
        agree = same * good + flip * e
        disagree = same * e + flip * good
        for pair in (
            (same * good**2 + flip * e**2, 32 * e * good, same * e**2 + flip * good**2),
            (32 * agree, 0, 32 * disagree),
        ):
            terms = (agree, disagree, *pair)
            result.append(
                32 ** (16 - draws)
                * prod(x**n for x, n in zip(terms, state, strict=True))
            )
    return tuple(result)


def _reward(mass):
    # The classifier is fixed to the independent model, even on shared errors.
    # Double the contribution to retain integers for ties worth half a hit.
    cache, shared_cache, change, shared_change = mass
    if cache == change:
        return cache + change, shared_cache + shared_change
    if cache > change:
        return 2 * cache, 2 * shared_cache
    return 2 * change, 2 * shared_change


def check(states, actions):
    """Validate the entire policy and return accuracies by policy and error model.

    Rows use the original direction objective and the new cause objective.
    Columns allow independent errors and then force both copies to agree.
    """
    if (
        states.ndim != 2
        or states.shape[1] != 5
        or actions.shape != (len(states),)
        or states.dtype.kind not in "iu"
        or actions.dtype.kind not in "iu"
        or not np.isin(actions, (-1, 0, 1, 2)).all()
    ):
        raise ValueError("Expected five integer counts and one action per state")
    policy = {
        tuple(row): a for row, a in zip(states.tolist(), actions.tolist(), strict=True)
    }
    # All nonnegative counts within the budget are feasible. Each pair can
    # be realized by querying a new site and then its other replica.
    layers = [[] for _ in range(9)]
    for state in product(range(9), range(9), range(5), range(5), range(5)):
        spent = sum(state) + sum(state[2:])
        if spent <= 8:
            layers[spent].append(state)
    expected = {s for layer in layers for s in layer}
    if len(policy) != len(states) or set(policy) != expected:
        raise ValueError("Missing, duplicated or infeasible state")

    masses = {s: _masses(s) for s in expected}
    values = {}
    for depth in range(8, -1, -1):
        for s in layers[depth]:
            if depth == 8:
                if policy[s] != -1:
                    raise ValueError("A terminal state must stop")
                # Both policies apply the same classifier at a given leaf.
                payoff = _reward(masses[s])
                values[s] = payoff + payoff
                continue
            choices = {}
            for a, left, right in _children(s):
                if any(
                    masses[left][k] + masses[right][k] != masses[s][k] for k in range(4)
                ):
                    raise ArithmeticError(
                        "Child likelihoods do not partition the parent"
                    )
                choices[a] = tuple(values[left][k] + values[right][k] for k in range(4))
            # No branch probabilities are needed. The integer values already
            # include all observations from the root down to a specific leaf.
            optimal = min(choices, key=lambda a: (-choices[a][2], a))
            if policy[s] != optimal:
                raise ValueError(f"Incorrect cause decision at {s}")
            old = best(s)[1]
            values[s] = choices[old][:2] + choices[optimal][2:]

    # Equal regime priors and double rewards contribute factors of two each.
    return np.array(
        [num / (4 * _DENOM) for num in values[_ROOT]], dtype=np.float64
    ).reshape(2, 2)
