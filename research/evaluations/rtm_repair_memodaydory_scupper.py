"""SCUPPER. Transfer and optional verification of a shared error mechanism.

The extra probe is a *different* error pair, independent of the current pair
given the new type. The current observation is uniform under either type.
XOR and OR use the same information and pay at most one probe fee together.
Only the oracle may plan with the true new type. No deployment labels enter
a policy. All internal calculations and comparisons use rational arithmetic.
"""

import json
from collections import Counter
from fractions import Fraction as F
from functools import cache
from math import comb
from typing import NamedTuple

ERRORS = (F(1, 4), F(1, 3))
TRANSITIONS = (F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(7, 8), F(1))
SIZES = (0, 1, 4, 16)
COST = F(1, 200)
RULES = ("transfer", "trust", "ignore", "invert", "product", "oracle")
PLANS = ("never", "selective", "always")


@cache
def noise(p, w):
    """Mass on 00,01,10,11 given probability w of complete copying."""
    independent = (1 - w) * p * (1 - p)
    return (1 - p - independent, independent, independent, p - independent)


def histories(n, p):
    """Posterior of the previous type and its unconditional history mass.

    Any disagreement rules out copying. Otherwise a record containing k
    pairs 11 and n-k pairs 00 has copied likelihood L and independent
    likelihood L squared. The two old types have equal prior probabilities.
    """
    if n < 0 or not 0 < p < 1:
        raise ValueError("Invalid old history parameters")
    unmatched = (1 - (p * p + (1 - p) ** 2) ** n) / 2
    if unmatched:
        yield F(0), unmatched
    for k in range(n + 1):
        likelihood = p**k * (1 - p) ** (n - k)
        yield 1 / (1 + likelihood), comb(n, k) * likelihood * (1 + likelihood) / 2


def transfer(rho, q):
    return 1 - q + (2 * q - 1) * rho


def update(p, w, sample):
    """The two impossible-under-copy observations override even certainty."""
    if sample in (1, 2):
        return F(0)
    return w * noise(p, F(1))[sample] / noise(p, w)[sample]


class Read(NamedTuple):
    xor: int
    disjunction: int
    p11: F
    best_accuracy: F


@cache
def read(p, w, observation):
    errors = noise(p, w)
    q00, q11 = errors[observation], errors[observation ^ 3]
    old = int(2 * (q00 + q11) <= 1)
    new = int(2 * q00 <= 1)
    if p in ERRORS:
        expected_zero = observation == 0 and (p == F(1, 4) or w > F(1, 4))
        if (not new) != expected_zero or old != int(observation in (1, 2)):
            raise ArithmeticError("Unexpected decision threshold")
    return Read(old, new, q11, max(q00, 1 - q00))


@cache
def plan(p, w, observation):
    initial = read(p, w, observation)
    after = tuple(read(p, update(p, w, z), observation) for z in range(4))
    gain = (
        sum(
            m * result.best_accuracy
            for m, result in zip(noise(p, w), after, strict=True)
        )
        - initial.best_accuracy
    )
    # Independent algebraic check, not used to compute the policy.
    if p in ERRORS:
        closed = F(0)
        if p == F(1, 3) and observation == 0:
            closed = (max(0, 22 * w - 4) + max(0, 10 * w - 1) - max(0, 36 * w - 9)) / F(
                81
            )
        if gain != closed:
            raise ArithmeticError("Probe value identity failed")
    return initial, after, gain


def _change(totals, old, new, correct, mass, prefix):
    if old != new:
        totals[prefix + "Fixed"] += mass * correct
        totals[prefix + "Lost"] += mass * (1 - correct)


@cache
def _performance(p, w, actual):
    """Evaluate actions planned at w in a fixed new environment.

    Conditional on this type, the probe distribution is the same for every
    current observation. The current hidden pair is integrated separately.
    """
    truth = noise(p, actual)
    outcomes = {name: Counter() for name in PLANS}
    for observation in range(4):
        before, after, gain = plan(p, w, observation)
        t00, t11 = truth[observation], truth[observation ^ 3]
        odd = 1 - t00 - t11
        for name, ask in zip(PLANS, (False, gain > COST, True), strict=True):
            stats = outcomes[name]
            stats["probe"] += int(ask) * F(1, 4)
            cases = zip(truth, after, strict=True) if ask else ((F(1), before),)
            for chance, result in cases:
                if not chance:
                    continue
                mass = chance / 4
                correct = 1 - t00 if result.disjunction else t00
                stats["orAccuracy"] += mass * correct
                stats["xorAccuracy"] += mass * (odd if result.xor else 1 - odd)
                stats["brier11"] += mass * (result.p11**2 + (1 - 2 * result.p11) * t11)
                _change(
                    stats,
                    before.disjunction,
                    result.disjunction,
                    correct,
                    mass,
                    "probe",
                )
                _change(
                    stats, result.xor, result.disjunction, correct, mass, "revision"
                )
    for stats in outcomes.values():
        stats["net"] = stats["orAccuracy"] - COST * stats["probe"]
        if (
            stats["orAccuracy"] - outcomes["never"]["orAccuracy"]
            != stats["probeFixed"] - stats["probeLost"]
        ):
            raise ArithmeticError("Unmatched probe changes")
    return outcomes


@cache
def _answers(p, w):
    """All OR decisions at observation 00, when the other policy sees the same probe."""
    initial, post, gain = plan(p, w, 0)
    constant = (initial.disjunction,) * 4
    updated = tuple(item.disjunction for item in post)
    return constant, updated if gain > COST else constant, updated


def _paired(p, w, reference, actual):
    # read() verifies that away from 00 the decision cannot differ.
    truth = noise(p, actual)
    for left, right in zip(_answers(p, w), _answers(p, reference), strict=True):
        yield sum(m for m, a, b in zip(truth, left, right, strict=True) if a != b) / F(
            4
        )


def study(p, q, n):
    totals = {rule: {name: Counter() for name in PLANS} for rule in RULES}
    checked = F(0)
    for rho, weight in histories(n, p):
        w = transfer(rho, q)
        for actual, share in ((F(0), 1 - w), (F(1), w)):
            if not share:
                continue
            probability = weight * share
            checked += probability
            assumed = (w, rho, F(1, 2), 1 - rho, F(0), actual)
            for rule, belief in zip(RULES, assumed, strict=True):
                scores = _performance(p, belief, actual)
                for name, different in zip(
                    PLANS, _paired(p, belief, w, actual), strict=True
                ):
                    row = totals[rule][name]
                    for key, val in scores[name].items():
                        row[key] += probability * val
                    row["orDiffVsTransfer"] += probability * different
    if checked != 1:
        raise ArithmeticError("History mass must be one")
    output = {}
    reference = totals["transfer"]["selective"]["net"]
    fields = (
        "orAccuracy",
        "xorAccuracy",
        "brier11",
        "probe",
        "net",
        "probeFixed",
        "probeLost",
        "revisionFixed",
        "revisionLost",
        "orDiffVsTransfer",
    )
    for rule in RULES:
        output[rule] = {}
        for name in PLANS:
            data = totals[rule][name]
            if data["net"] > totals["oracle"]["never"]["net"]:
                raise ArithmeticError("Exceeded known-type upper bound")
            if rule != "oracle" and data["net"] > reference:
                raise ArithmeticError("Exceeded posterior optimum")
            row = {key: data[key] for key in fields}
            row["netGapToSelectiveTransfer"] = reference - data["net"]
            output[rule][name] = row
    if p == F(1, 4) and any(totals[rule]["selective"]["probe"] for rule in RULES):
        raise ArithmeticError("Unexpected verification for p=1/4")
    benefit = {rule: reference - totals[rule]["selective"]["net"] for rule in RULES}
    return {
        "strictVsIgnoreAndTrust": min(benefit["ignore"], benefit["trust"]) > 0,
        "transferMinusSelective": benefit,
        "transferGainVsNever": reference - totals["transfer"]["never"]["net"],
        "transferGainVsAlways": reference - totals["transfer"]["always"]["net"],
        "policies": output,
    }


def _public(value):
    if isinstance(value, F):
        return float(value)
    if isinstance(value, dict):
        return {key: _public(v) for key, v in value.items()}
    return value


def report():
    grid = {}
    wins = []
    summary = []
    for p in ERRORS:
        grid[str(p)] = {}
        for q in TRANSITIONS:
            grid[str(p)][str(q)] = {}
            for n in SIZES:
                row = study(p, q, n)
                grid[str(p)][str(q)][str(n)] = row
                result = row["policies"]["transfer"]["selective"]
                delta = row["transferMinusSelective"]
                condition = [str(p), str(q), n]
                if row["strictVsIgnoreAndTrust"]:
                    wins.append(condition)
                summary.append(
                    condition
                    + [
                        float(x)
                        for x in (
                            result["probe"],
                            result["net"],
                            row["transferGainVsNever"],
                            delta["ignore"],
                            delta["trust"],
                        )
                    ]
                )
    return {
        "probeCost": str(COST),
        "conditions": len(summary),
        "strictWinCount": len(wins),
        "strictWins": wins,
        "columns": [
            "p",
            "q",
            "history",
            "transferProbe",
            "transferNet",
            "gainVsNever",
            "gainVsIgnore",
            "gainVsTrust",
        ],
        "summary": summary,
        "byError": _public(grid),
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
