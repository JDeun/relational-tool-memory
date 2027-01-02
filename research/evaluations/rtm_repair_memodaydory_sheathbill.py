"""SHEATHBILL. Exact filtering and scoring under two changing conventions."""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

# Positive first in each coordinate, with C breaking joint ties before E.
SIGNS = (1, -1)
STATES = tuple(product(SIGNS, repeat=2))
CHANGES = ("none", "e_only", "c_only", "both")
POLICIES = ("filter", "static", "recent")


def prior(h, step=1):
    """Unconditional state probabilities just before observation step."""
    bias = Q(1, 2) * (1 - 2 * h) ** (step - 1)
    return tuple((1 + c * bias) * (1 + e * bias) / 4 for c, e in STATES)


def transition(h):
    return ((1 - h) ** 2, (1 - h) * h, h * (1 - h), h**2)


def advance(mass, h):
    # State indices are two bits (C negative, E negative).
    weights = transition(h)
    return tuple(sum(p * weights[i ^ j] for i, p in enumerate(mass)) for j in range(4))


def observe(mass, step, sign):
    error = Q(3, 8) if step % 2 else Q(1, 4)
    return tuple(
        p * (1 - error if sign == (c * e if step % 2 else e) else error)
        for p, (c, e) in zip(mass, STATES, strict=True)
    )


def forward(history, h, start=1):
    """Joint mass of the supplied observations and the final pair of signs."""
    mass = prior(h, start)
    for step, sign in enumerate(history, start):
        if step > start:
            mass = advance(mass, h)
        mass = observe(mass, step, sign)
    return mass


class Decision(NamedTuple):
    pair: int
    positive: bool
    probability: Q


def decide(mass):
    probability = (mass[0] + mass[1]) / sum(mass)
    return Decision(
        max(range(4), key=mass.__getitem__), probability >= Q(1, 2), probability
    )


def predictions(history, h):
    return {
        "filter": decide(forward(history, h)),
        "static": decide(forward(history, Q(0))),
        "recent": decide(forward(history[-2:], h, len(history) - 1)),
    }


def split(history, h):
    """Scorer only. Split the joint mass by changes just before the last two readings."""
    prefix = forward(history[:-2], h)
    pieces = {}
    for mask, weight in enumerate(transition(h)):
        selected = tuple(weight * prefix[i ^ mask] for i in range(4))
        previous = observe(selected, len(history) - 1, history[-2])
        pieces[CHANGES[mask]] = observe(advance(previous, h), len(history), history[-1])
    pieces["all"] = tuple(map(sum, zip(*pieces.values(), strict=True)))
    pieces["one"] = tuple(
        a + b for a, b in zip(pieces["c_only"], pieces["e_only"], strict=True)
    )
    assert pieces["all"] == forward(history, h)
    return pieces


def performance(decision, joint):
    plus = joint[0] + joint[1]
    minus = joint[2] + joint[3]
    return {
        "pair": joint[decision.pair],
        "c": plus if decision.positive else minus,
        "brier": plus * (1 - decision.probability) ** 2
        + minus * decision.probability**2,
    }


def serialize(row, probability):
    # Keep Brier comparisons exact until the final display. The common
    # denominator can grow with all 256 histories' squared posterior odds.
    return {
        key: format(float(value / probability), ".17g")
        if key == "brier"
        else str(value / probability)
        for key, value in row.items()
    }


def evaluate(h):
    frequencies = dict(zip(CHANGES, transition(h), strict=True))
    frequencies.update(all=Q(1), one=2 * h * (1 - h))
    masses = dict.fromkeys(frequencies, Q(0))
    totals = {label: {method: {} for method in POLICIES} for label in frequencies}
    for history in product(SIGNS, repeat=8):
        decisions = predictions(history, h)
        for label, joint in split(history, h).items():
            masses[label] += sum(joint)
            for method, decision in decisions.items():
                row = totals[label][method]
                for metric, amount in performance(decision, joint).items():
                    row[metric] = row.get(metric, Q(0)) + amount
    assert masses == frequencies
    for method in ("static", "recent"):
        full, other = totals["all"]["filter"], totals["all"][method]
        assert full["pair"] >= other["pair"] and full["c"] >= other["c"]
        assert full["brier"] <= other["brier"]
    return {
        label: {
            "mass": probability,
            "conditional": {
                method: serialize(row, probability)
                for method, row in totals[label].items()
            }
            if probability
            else None,
        }
        for label, probability in masses.items()
    }


if __name__ == "__main__":
    study = {str(h): evaluate(h) for h in (Q(0), Q(1, 16), Q(1, 4))}
    print(json.dumps(study, default=str, separators=(",", ":"), sort_keys=True))
