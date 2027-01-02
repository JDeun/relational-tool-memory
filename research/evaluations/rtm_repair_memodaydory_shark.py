"""SHARK. Value a one-time diagnostic for a two-action task with fixed wiring."""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

SIGNS = (-1, 1)
PROB = (Q(9, 16), Q(5, 8))
CHECK = {"A": Q(7, 8), "B": Q(3, 4)}
PRICES = {"equal": (Q(1, 16), Q(1, 16)), "unequal": (Q(1, 64), Q(1, 8))}


class Plan(NamedTuple):
    first: int
    minus: int
    plus: int

    def second(self, z):
        return self.plus if z > 0 else self.minus

    def code(self):
        return "".join("+" if bit > 0 else "-" for bit in self)


PLANS = tuple(Plan(*p) for p in product(SIGNS, repeat=3))
FIXED = tuple(p for p in PLANS if p.minus == p.plus)


class Score(NamedTuple):
    first: Q
    final: Q
    joint: Q

    def record(self):
        return {k: str(v) for k, v in self._asdict().items()}


def bit_mass(p, sign):
    return p if sign == 1 else 1 - p


def exposed(wire, plan):
    """Only the first report, not its correctness, enters the second action."""
    a, b = wire
    reports = dict.fromkeys(product(SIGNS, repeat=2), Q())
    first = final = joint = Q()
    for y1, y2, z1, z2 in product(SIGNS, repeat=4):
        p = Q(7 if plan.first == a else 5, 8)
        q = Q(7 if plan.second(z1) == plan.first * b * y1 else 5, 8)
        mass = bit_mass(p, z1 * y1) * bit_mass(q, z2 * y2) / 4
        reports[z1, z2] += mass
        first += mass * (z1 == y1)
        final += mass * (z2 == y2)
        joint += mass * (z1 == y1 and z2 == y2)
    # With no labels the report pair has the same law on every wire, so
    # future uses do not change the posterior under any of these policies.
    if set(reports.values()) != {Q(1, 4)}:
        raise ArithmeticError("informative report history")
    return Score(first, final, joint)


def direct(p_a, p_b, plan):
    u, v = 2 * p_a - 1, 2 * p_b - 1
    first = Q(3, 4) + plan.first * u / 8
    cross = plan.first * v * (plan.plus - plan.minus) / 2
    final = Q(3, 4) + cross * (2 * first - 1) / 8
    return Score(first, final, first * (Q(3, 4) + cross / 8))


def posterior(check, z):
    weights = {}
    for a, b in product(SIGNS, repeat=2):
        p = bit_mass(PROB[0], a) * bit_mass(PROB[1], b)
        if check != "none":
            truth = a if check == "A" else b
            p *= bit_mass(CHECK[check], truth * z)
        weights[a, b] = p
    mass = sum(weights.values())
    return mass, {k: v / mass for k, v in weights.items()}


def average(scores, weights):
    return Score(*(sum(weights[k] * v[i] for k, v in scores.items()) for i in range(3)))


def best(scores, plans):
    # Tie-break on immediate accuracy. The same plan must maximize both
    # marginal rewards for this shortcut to hold at every nonnegative weight.
    optimum = max((scores[p] for p in plans), key=lambda s: (s.final, s.first))
    if optimum.first != max(scores[p].first for p in plans):
        raise ArithmeticError("first-reward tradeoff")
    return optimum, [p.code() for p in plans if scores[p][:2] == optimum[:2]]


def evaluate(check, table):
    cases = {}
    masses = {}
    adaptive = {}
    fixed = {}
    for z in SIGNS if check != "none" else (0,):
        masses[z], wire = posterior(check, z)
        p_a = wire[1, 1] + wire[1, -1]
        p_b = wire[1, 1] + wire[-1, 1]
        scores = {p: average(table[p], wire) for p in PLANS}
        if any(direct(p_a, p_b, p) != score for p, score in scores.items()):
            raise ArithmeticError("direct policy mismatch")
        adaptive[z], codes = best(scores, PLANS)
        fixed[z], static = best(scores, FIXED)
        cases[z] = {
            "mass": str(masses[z]),
            "p_a": str(p_a),
            "p_b": str(p_b),
            "adaptive": codes,
            "fixed": static,
            "scores": {p.code(): v.record() for p, v in scores.items()},
        }
    if sum(masses.values()) != 1:
        raise ArithmeticError("invalid check")
    return average(adaptive, masses), average(fixed, masses), cases


def information(check):
    # For binary entropy H, 2^(64 I) is an exact rational here. This avoids
    # relying on floating-point logarithms to rank the two diagnostics.
    p = posterior(check, 1)[0]

    def term(x):
        count = 64 * x
        if count.denominator != 1:
            raise ValueError("not a multiple of 1/64")
        m = int(count)
        return m**m * (64 - m) ** (64 - m)

    ratio = Q(term(CHECK[check]), term(p))
    return {"positive": str(p), "accuracy": str(CHECK[check]), "two_to_64I": str(ratio)}


def winning_intervals(slopes, fees):
    """All integer N>=1 for which each N*slope-fee is optimal, including ties."""
    result = {}
    for k in slopes:
        low, high = 1, None
        for j in slopes:
            d = slopes[k] - slopes[j]
            cost = fees[k] - fees[j]
            if d > 0:
                low = max(low, -((-cost) // d))
            elif d < 0:
                upper = cost // d
                high = upper if high is None else min(high, upper)
            elif cost > 0:
                high = 0
        if high is None or low <= high:
            result[k] = [low, high]
    return result


def boundaries(scores, fees):
    a, b = scores["A"], scores["B"]
    denom = a.first - b.first
    if denom <= 0:
        raise ArithmeticError("unexpected first-answer gain")
    # A and B tie at w=intercept+correction/N. Also compare to no check.
    return {
        "prices": {k: str(x) for k, x in fees.items()},
        "final_only": winning_intervals({k: s.final for k, s in scores.items()}, fees),
        "both_answers": winning_intervals(
            {k: s.final + s.first for k, s in scores.items()}, fees
        ),
        "weight_tie_constant": str((b.final - a.final) / denom),
        "weight_tie_per_inverse_use": str((fees["A"] - fees["B"]) / denom),
    }


def audit():
    table = {p: {w: exposed(w, p) for w in product(SIGNS, repeat=2)} for p in PLANS}
    scores = {}
    rows = {}
    for check in ("none", "A", "B"):
        score, fixed, cases = evaluate(check, table)
        scores[check] = score
        rows[check] = {
            "adaptive": score.record(),
            "fixed": fixed.record(),
            "cases": cases,
        }
    info = {k: information(k) for k in CHECK}
    if not (
        Q(info["A"]["two_to_64I"]) > Q(info["B"]["two_to_64I"])
        and scores["B"].final > scores["A"].final
    ):
        raise ArithmeticError("no reversal")
    return {
        "plan_order": ["first", "after_minus", "after_plus"],
        "checks": rows,
        "information": info,
        "adaptive_plans": len(PLANS),
        "fixed_plans": len(FIXED),
        "direct_checks": len(PLANS) * sum(len(row["cases"]) for row in rows.values()),
        "boundaries": {
            key: boundaries(scores, {"none": Q(), "A": a, "B": b})
            for key, (a, b) in PRICES.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
