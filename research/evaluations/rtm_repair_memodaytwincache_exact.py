"""Exact eight-query benchmark for two exchangeable caches at 32 sites.

One latent regime governs all sites. Conditional on it, sites are independent.
The two regimes exchange the physical change rate and the first cache error
rate. The second cache either draws a new error or shares the first error.

The ceiling is for expected correct directions with these known priors and
unit observation costs. It does not model inference latency, language scores,
or a deployment with unknown error correlations. An estimated tie keeps the
old direction and is scored under the actual error model.
"""

from fractions import Fraction
from functools import cache
from math import prod
from operator import index

_START = (0, 0, 0, 0, 0)
_REGIMES = ((1, 12), (12, 1))  # Change and error numerators in units of 1/32.
_HALF = Fraction(1, 2)
_POLICIES = ("fresh", "pairs", "conflicts", "uniform", "dp")


def _validate(state):
    if len(state) != 5 or any(index(n) < 0 for n in state):
        raise ValueError("Expected counts for 0, 1, 00, 01, 11")
    counts = tuple(map(index, state))
    if _spent(counts) > 8:
        raise ValueError("More than eight cache reads")
    return counts


def _spent(state):
    return state[0] + state[1] + 2 * sum(state[2:])


@cache
def _site(regime, shared):
    """Return (unchanged mass, flipped mass) for each local evidence pattern."""
    q, e = (Fraction(n, 32) for n in regime)
    base = 1 - q, q
    zero = (1 - q) * (1 - e), q * e
    one = (1 - q) * e, q * (1 - e)
    if shared:
        return base, zero, one, zero, (0, 0), one
    # Use one *ordered* likelihood for 01 or 10. Both orders have the same
    # mass, and a particular next response has just one order given the first.
    same_zero = zero[0] * (1 - e), zero[1] * e
    different = zero[0] * e, zero[1] * (1 - e)
    same_one = one[0] * e, one[1] * (1 - e)
    return base, zero, one, same_zero, different, same_one


@cache
def _likelihood(state, shared):
    # The common prior mass 1/2 and the policy's action probabilities cancel
    # when conditioning on a realized transcript.
    return tuple(
        prod(
            sum(local) ** count
            for local, count in zip(_site(r, shared)[1:], state, strict=True)
        )
        for r in _REGIMES
    )


@cache
def belief(state, shared=False):
    """Posterior flip probabilities for unseen, 0, 1, 00, 01 and 11.

    Under shared errors, 01 cannot occur. Its unused entry is neutral and a
    state actually containing such a pair is rejected.
    """
    state = _validate(state)
    weights = _likelihood(state, shared)
    total = sum(weights)
    if not total:
        raise ValueError("An inconsistent pair cannot arise under shared errors")
    result = []
    for j in range(6):
        if shared and j == 4:
            result.append(_HALF)
            continue
        mass = Fraction()
        for regime, weight in zip(_REGIMES, weights, strict=True):
            local = _site(regime, shared)[j]
            mass += weight * local[1] / sum(local)
        result.append(mass / total)
    return tuple(result)


def _reward(state, shared, assume_shared):
    truth = belief(state, shared)
    estimate = belief(state, assume_shared)
    sizes = (32 - sum(state), *state)
    score = Fraction()
    for n, p, decision in zip(sizes, truth, estimate, strict=True):
        score += n * (p if decision > _HALF else 1 - p)
    return score


@cache
def _branches(state, action, shared):
    """Return conditional probabilities and successor counts for one read."""
    total = sum(_likelihood(state, shared))
    outcomes = []
    for bit in (0, 1):
        counts = list(state)
        if action == 0:
            counts[bit] += 1
        else:
            # Repeat a singleton only. The number of ones identifies the
            # unordered pair's bin irrespective of which cache was read first.
            first = action - 1
            counts[first] -= 1
            counts[2 + first + bit] += 1
        after = tuple(counts)
        mass = sum(_likelihood(after, shared))
        if mass:
            outcomes.append((mass / total, after))
    if sum(p for p, _ in outcomes) != 1:
        raise ArithmeticError("Invalid predictive distribution")
    return tuple(outcomes)


@cache
def best(state, shared=False):
    """Return (expected total correct, action) with an eight-read horizon.

    Actions are 0 fresh, 1 repeat a zero, 2 repeat a one, -1 terminal.
    Exact ties favor the lowest feasible action. Only singleton sites can be
    revisited, and identical evidence makes all sites in a class equivalent.
    """
    state = _validate(state)
    if shared and state[3]:
        raise ValueError("An inconsistent pair cannot arise under shared errors")
    if _spent(state) == 8:
        return _reward(state, shared, shared), -1
    winner = Fraction(-1), -1
    for action in range(3):
        if action and not state[action - 1]:
            continue
        score = sum(
            p * best(after, shared)[0] for p, after in _branches(state, action, shared)
        )
        if score > winner[0]:
            winner = score, action
    return winner


def _actions(policy, state, assume_shared):
    if policy == "dp":
        return ((1, best(state, assume_shared)[1]),)
    if policy == "fresh" or _spent(state) < (4 if policy == "pairs" else 6):
        return ((1, 0),)
    zeros, ones = state[:2]
    if policy == "uniform":
        # Drawing two distinct sites uniformly from six is equivalent to
        # repeating two preassigned positions by exchangeability.
        return tuple(
            (Fraction(n, zeros + ones), action)
            for action, n in enumerate((zeros, ones), 1)
            if n
        )
    if policy == "pairs":
        return ((1, 1 if zeros else 2),)
    return ((1, 2 if ones else 1),)


@cache
def _value(policy, state, shared, assume_shared):
    if _spent(state) == 8:
        return _reward(state, shared, assume_shared)
    return sum(
        choose * p * _value(policy, after, shared, assume_shared)
        for choose, action in _actions(policy, state, assume_shared)
        for p, after in _branches(state, action, shared)
    )


def value(policy, shared=False, *, assume_shared=None):
    """Exact expected correct count under a fixed allocation or the optimal DP.

    'fresh' reads eight different sites. 'pairs' reads both copies of four.
    'conflicts' and 'uniform' read six distinct sites then repeat two, either
    prioritizing disagreements with history or sampling without replacement.
    'dp' optimizes all eight decisions. Each policy uses the same Bayesian
    terminal reader under its assumed replica model.

    Set shared=True, assume_shared=False to replay the independent reader and
    its action choices when both replicas are in fact stale together.
    """
    if policy not in _POLICIES:
        raise ValueError(f"Unknown observation policy: {policy}")
    if assume_shared is None:
        assume_shared = shared
    if assume_shared and not shared:
        raise ValueError("A shared-only reader cannot interpret inconsistent pairs")
    return _value(policy, _START, shared, assume_shared)
