"""Exact adaptive source selection with known rates and fresh noisy observations."""

from fractions import Fraction
from functools import cache
from numbers import Rational
from operator import index


def optimal(q, e, budget=8, sites=32):
    """Maximum expected MAP hits with independent sites and at most two reads each.

    q is the probability of a changed source. Each fresh reply independently
    disagrees with that site's true source with probability e. The policy sees
    only the replies. A twice-read site is scored and removed from the state.
    """
    if any(not isinstance(p, Rational) or not 0 <= p <= 1 for p in (q, e)):
        raise ValueError("Expected rational probabilities in [0, 1]")
    q, e = Fraction(q), Fraction(e)
    budget, sites = index(budget), index(sites)
    if not 0 <= budget <= min(2 * sites, 32):
        raise ValueError("Invalid number of sites or reads")

    # Joint masses for the hidden old/new states after a reply agreeing with
    # or contradicting the historical direction, respectively.
    first = (((1 - q) * (1 - e), q * e), ((1 - q) * e, q * (1 - e)))
    probability = tuple(sum(row) for row in first)
    stop, finish = [], []
    for old, new in first:
        mass = old + new
        if not mass:
            # An impossible first reply never enters the Bellman recursion.
            stop.append(Fraction(0))
            finish.append(Fraction(0))
            continue
        stop.append(max(old, new) / mass)
        # After the second reply this site's posterior cannot affect any
        # other site. Sum the two possible terminal MAP contributions now.
        finish.append(
            (max(old * (1 - e), new * e) + max(old * e, new * (1 - e))) / mass
        )

    @cache
    def value(left, unseen, agree, disagree):
        best = unseen * max(1 - q, q) + agree * stop[0] + disagree * stop[1]
        if not left:
            return best
        if unseen:
            fresh = Fraction(0)
            if probability[0]:
                fresh += probability[0] * value(
                    left - 1, unseen - 1, agree + 1, disagree
                )
            if probability[1]:
                fresh += probability[1] * value(
                    left - 1, unseen - 1, agree, disagree + 1
                )
            best = max(best, fresh)
        if agree:
            best = max(best, finish[0] + value(left - 1, unseen, agree - 1, disagree))
        if disagree:
            best = max(best, finish[1] + value(left - 1, unseen, agree, disagree - 1))
        return best

    return value(budget, sites, 0, 0)
