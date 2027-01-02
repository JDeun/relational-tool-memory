"""MANGO. Independent rational check for a single calibration of the wire."""

import json
from fractions import Fraction
from functools import cache
from itertools import product

SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
CONTROLS = tuple(product(SIGNS, repeat=4))
HALF = Fraction(1, 2)
COST = Fraction(1, 64)


@cache
def likelihoods(role, bias, control):
    """Positive response probabilities conditional on c=0 and c=1."""
    x, y, error, wire = control
    target = y if role else x
    base = Fraction(16 + 2 * bias + 5 * target, 32)
    noise = Fraction(6 * target * error, 32)
    return base + noise, base + wire * noise


@cache
def posterior(role, bias, control):
    """For D=-1,+1 return P(D) and P(c=1 | D) under the fair prior."""
    p0, p1 = likelihoods(role, bias, control)
    positive = (p0 + p1) / 2
    return (
        (1 - positive, HALF * (1 - p1) / (1 - positive)),
        (positive, HALF * p1 / positive),
    )


@cache
def concentration(role, bias, control):
    return sum(
        probability * (p**2 + (1 - p) ** 2)
        for probability, p in posterior(role, bias, control)
    )


@cache
def hypotheses(accuracy, history):
    """Joint probabilities of each X,Y pair and this U,V,W history."""
    u, v, w = history
    pu, pv, pw = (Fraction(n, 16) for n in accuracy)
    return tuple(
        Fraction(1, 4)
        * (pu if u == x else 1 - pu)
        * (pv if v == y else 1 - pv)
        * (pw if w == x * y else 1 - pw)
        for x, y in PAIRS
    )


@cache
def responses(role, bias, p, u, wire):
    # Unlike calibration, E is latent and varies with the hypothesized X.
    probabilities = []
    for x, y in PAIRS:
        common, transmitted = likelihoods(role, bias, (x, y, u * x, wire))
        probabilities.append((1 - p) * common + p * transmitted)
    return tuple(probabilities)


def call_value(masses, probabilities):
    yes = tuple(m * q for m, q in zip(masses, probabilities, strict=True))
    no = tuple(m - y for m, y in zip(masses, yes, strict=True))
    return max(no) + max(yes) - COST * sum(masses)


@cache
def predict(setting, p):
    """Optimize each history separately, including the cost of prediction calls."""
    u, v, w, role, bias = setting
    total = Fraction(0)
    for history in product(SIGNS, repeat=3):
        masses = hypotheses((u, v, w), history)
        best = max(masses)
        for wire in (1, -1):
            probabilities = responses(role, bias, p, history[0], wire)
            best = max(best, call_value(masses, probabilities))
        total += best
    return total


def evaluate(setting):
    role, bias = setting[-2:]
    scores = {
        control: sum(
            probability * predict(setting, p)
            for probability, p in posterior(role, bias, control)
        )
        for control in CONTROLS
    }
    # max takes the first maximizer in negative-first product order.
    best = max(CONTROLS, key=scores.__getitem__)
    probe = max(CONTROLS, key=lambda c: concentration(role, bias, c))
    passive = max(scores[c] for c in CONTROLS if c[-1] == 1)
    oracle = HALF * (predict(setting, Fraction(0)) + predict(setting, Fraction(1)))
    return {
        "setting": setting,
        "passive": str(passive),
        "active": str(scores[best]),
        "gini": str(scores[probe]),
        "oracle": str(oracle),
        "best": best,
        "probe": probe,
    }


if __name__ == "__main__":
    grid = (8, 10, 12, 14)
    settings = product(range(8, 16), grid, grid, (0, 1), (0, 1))
    print(json.dumps([evaluate(setting) for setting in settings], sort_keys=True))
