"""SAPPHIRE. Infer population orientation from paired, unlabelled tool calls."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

PRIORS = (Q(1, 8), Q(1, 2), Q(7, 8))
SIZES = (0, 1, 3, 7, 15, 31, 63)
PRICE = Q(1, 1024)


def disagreement(pi):
    """U and V agree iff A is the cause. One of two channel errors reverses this."""
    pi = Q(pi)
    if not 0 <= pi <= 1:
        raise ValueError("invalid population probability")
    odd = 2 * Q(1, 8) * Q(7, 8)
    return pi * odd + (1 - pi) * (1 - odd)


def binomial(p, n, k):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def minus(pi, n):
    """P(L=-1), with a strict negative majority. An empty panel defaults to +1."""
    if not isinstance(n, int) or n < 0:
        raise ValueError("invalid panel size")
    p = disagreement(pi)
    return sum((binomial(p, n, k) for k in range(n // 2 + 1, n + 1)), Q())


def states(p, n):
    """Preserve the designated first vote separately from the remaining count."""
    if not n:
        yield (0, 0), Q(1)
        return
    for k in range(n):
        mass = binomial(p, n - 1, k)
        rest = n - 1 - 2 * k
        yield (-1, rest), mass * p
        yield (1, rest), mass * (1 - p)


def correct(state):
    first, rest = state
    return -first, rest


def direction(state):
    return -1 if sum(state) < 0 else 1


def wrong(pi, neg):
    """At equal prevalence either direction is optimal, so neither is an error."""
    if pi == Q(1, 2):
        return Q()
    return neg if pi > Q(1, 2) else 1 - neg


def audit(pi, n):
    neg = minus(pi, n)
    p = disagreement(pi)
    transitions = {(i, j): Q() for i, j in product((-1, 1), repeat=2)}
    support = 0
    for original, mass in states(p, n):
        edited = correct(original)
        undone = correct(edited)
        redone = correct(undone)
        if original != undone or redone != edited:
            raise ArithmeticError("edit history")
        transitions[direction(original), direction(edited)] += mass
        support += 1
    stay, up = transitions[-1, -1], transitions[-1, 1]
    down = transitions[1, -1]
    if sum(transitions.values()) != 1 or stay + up != neg:
        raise ArithmeticError("counted states disagree with majority law")
    # For odd n the first vote matters iff all other votes sum to zero.
    if n % 2 and up + down != binomial(p, n - 1, n // 2):
        raise ArithmeticError("pivotal event")
    return {
        "pi": pi,
        "n": n,
        "calls": 2 * n,
        "cost": 2 * n * PRICE,
        "disagreement": p,
        "equivalent": pi == Q(1, 2),
        "minus": neg,
        "wrong": wrong(pi, neg),
        "states": support,
        "minus_to_plus": up,
        "plus_to_minus": down,
        "changed": up + down,
        "corrected_minus": stay + down,
        "corrected_wrong": wrong(pi, stay + down),
        "undo_restored": True,
        "redo_restored": True,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [audit(pi, n) for pi, n in product(PRIORS, SIZES)],
            sort_keys=True,
            default=str,
            allow_nan=False,
        )
    )
