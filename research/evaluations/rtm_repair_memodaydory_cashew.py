"""Independent CASHEW check using normalized rational posterior distributions."""

import json
from collections.abc import Iterable
from fractions import Fraction
from functools import cache
from itertools import product
from math import prod
from operator import itemgetter
from typing import NamedTuple

SIGNS = (-1, 1)
ANSWERS = tuple(product(SIGNS, repeat=2))
DEVICES = tuple(product((0, 1), repeat=3))
CONTROLS = tuple(product(SIGNS, repeat=4))
NORMAL = tuple(control for control in CONTROLS if control[-1] == 1)
COST = Fraction(1, 64)

Control = tuple[int, int, int, int]
Distribution = tuple[Fraction, ...]


class Metrics(NamedTuple):
    joint: Fraction
    calls: Fraction
    flip: Fraction

    @property
    def net(self) -> Fraction:
        return self.joint - COST * self.calls


def average(rows: Iterable[tuple[Fraction, Metrics]]) -> Metrics:
    joint = calls = flip = Fraction(0)
    for probability, result in rows:
        joint += probability * result.joint
        calls += probability * result.calls
        flip += probability * result.flip
    return Metrics(joint, calls, flip)


def prior(p: Fraction) -> Distribution:
    return tuple(prod(p if bit else 1 - p for bit in h) for h in DEVICES)


@cache
def positive(control: Control) -> Distribution:
    """P(D=+1 | h, control), in device order."""
    x, y, error, wire = control
    probabilities = []
    for role, bias, transmitted in DEVICES:
        target = y if role else x
        noise = error * wire if transmitted else error
        probabilities.append(Fraction(16 + target * (5 + 6 * noise) + 2 * bias, 32))
    return tuple(probabilities)


def split(
    weights: Distribution, likelihoods: Distribution
) -> tuple[Distribution, Distribution]:
    """Joint masses for D=-1 and D=+1, over devices or answers."""
    yes = tuple(
        w * likelihood for w, likelihood in zip(weights, likelihoods, strict=True)
    )
    no = tuple(w - mass for w, mass in zip(weights, yes, strict=True))
    return no, yes


def normalize(masses: Distribution) -> tuple[Fraction, Distribution]:
    total = sum(masses)
    return total, tuple(m / total for m in masses)


@cache
def branches(weights: Distribution, control: Control):
    """Return the probability and updated device distribution for each D."""
    return tuple(normalize(row) for row in split(weights, positive(control)))


def purity(weights: Distribution, control: Control) -> Fraction:
    return sum(p * sum(w * w for w in child) for p, child in branches(weights, control))


@cache
def question(u: int, v: int, w: int) -> tuple[Fraction, Distribution]:
    """P(U,V,W) and the four conditional answer probabilities."""
    masses = []
    for x, y in ANSWERS:
        masses.append(
            Fraction(1, 4)
            * Fraction(12 if u == x else 4, 16)
            * Fraction(11 if v == y else 5, 16)
            * Fraction(9 if w == x * y else 7, 16)
        )
    return normalize(tuple(masses))


def best_answer(masses: Distribution):
    return max(zip(ANSWERS, masses, strict=True), key=itemgetter(1))


def decide(
    answers: Distribution, normal: Distribution, flipped: Distribution
) -> Metrics:
    """Optimize after U,V,W. A strict improvement preserves stop, normal, flip order."""
    best = Metrics(best_answer(answers)[1], Fraction(0), Fraction(0))
    for flip, likelihoods in enumerate((normal, flipped)):
        no, yes = split(answers, likelihoods)
        hit = best_answer(no)[1] + best_answer(yes)[1]
        call = Metrics(hit, Fraction(1), Fraction(flip))
        if call.net > best.net:
            best = call
    return best


@cache
def predict(weights: Distribution) -> Metrics:
    # E is not observed here. Evaluate it separately for each candidate X.
    response = {
        c: sum(p * q for p, q in zip(weights, positive(c), strict=True))
        for c in CONTROLS
    }
    rows = []
    for u, v, w in product(SIGNS, repeat=3):
        probability, answers = question(u, v, w)
        normal = tuple(response[x, y, u * x, 1] for x, y in ANSWERS)
        flipped = tuple(response[x, y, u * x, -1] for x, y in ANSWERS)
        rows.append((probability, decide(answers, normal, flipped)))
    return average(rows)


def fixed(weights: Distribution, sequence: tuple[Control, ...]) -> Metrics:
    if not sequence:
        return predict(weights)
    return average(
        (p, fixed(child, sequence[1:])) for p, child in branches(weights, sequence[0])
    )


@cache
def policy(
    weights: Distribution, budget: int, mode: str
) -> tuple[Control | None, Metrics]:
    if budget == 0:
        return None, predict(weights)

    if mode == "fixed":
        # Both branches must use the same suffix. product orders entire sequences.
        choices = (
            (sequence[0], fixed(weights, sequence))
            for sequence in product(CONTROLS, repeat=budget)
        )
        return max(choices, key=lambda choice: choice[1].net)

    def evaluate(control: Control) -> Metrics:
        return average(
            (p, policy(child, budget - 1, mode)[1])
            for p, child in branches(weights, control)
        )

    if mode == "gini":
        control = max(CONTROLS, key=lambda c: purity(weights, c))
        return control, evaluate(control)

    available = NORMAL if mode == "passive" else CONTROLS
    return max(((c, evaluate(c)) for c in available), key=lambda choice: choice[1].net)


def report():
    results = {}
    for p in (Fraction(1, 4), Fraction(1, 2)):
        results[str(p)] = budgets = {}
        for budget in range(3):
            budgets[str(budget)] = policies = {}
            for mode in ("adaptive", "fixed", "passive", "gini"):
                first, metrics = policy(prior(p), budget, mode)
                policies[mode] = {
                    "first": first,
                    "net": str(metrics.net),
                    "joint": str(metrics.joint),
                    "calls": str(metrics.calls),
                    "flip": str(metrics.flip),
                }
    return results


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
