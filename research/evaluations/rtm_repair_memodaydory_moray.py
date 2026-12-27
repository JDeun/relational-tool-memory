"""MORAY. A paid action changes which evidence will be reliable next."""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

WIRES = ("A", "B")
SIGNS = (-1, 1)
FEE = Q(1, 16)
FIRST = Q(3, 4)


class Schedule(NamedTuple):
    start: str
    after_minus: int
    after_plus: int

    def channel(self, z):
        return self.after_minus if z < 0 else self.after_plus

    def code(self):
        return self.start + "".join("+" if j == 1 else "-" for j in self[1:])


SCHEDULES = tuple(Schedule(*x) for x in product(WIRES, SIGNS, SIGNS))
FIXED = tuple(x for x in SCHEDULES if x.after_minus == x.after_plus)


class Result(NamedTuple):
    first: Q
    second: Q
    joint: Q

    @property
    def net(self):
        return self.first + self.second - 2 * FEE

    def record(self):
        return {k: str(v) for k, v in self._asdict().items()} | {"net": str(self.net)}


def enumerate_outcomes(wire, plan):
    """Policy input is Z1 only. Both reports are used as the corresponding answers."""
    total = first = second = joint = Q()
    for y1, y2, u, z1, z2 in product(SIGNS, repeat=5):
        preferred = y1 if plan.start == wire else u
        j = plan.channel(z1)
        rate = Q(7, 8) if j == preferred else Q(5, 8)
        hit1 = z1 == y1
        hit2 = z2 == y2
        mass = Q(1, 8) * (FIRST if hit1 else 1 - FIRST) * (rate if hit2 else 1 - rate)
        total += mass
        first += mass * hit1
        second += mass * hit2
        joint += mass * (hit1 and hit2)
    if total != 1:
        raise ArithmeticError("not a probability law")
    return Result(first, second, joint)


def direct(p_a, plan):
    """E[M|Z1] = P(start=W) Z1/2. On a correct first answer the factor is 1."""
    matched = p_a if plan.start == "A" else 1 - p_a
    aligned = Q(plan.after_plus - plan.after_minus, 2)
    second = Q(3, 4) + matched * aligned / 16
    joint = FIRST * (Q(3, 4) + matched * aligned / 8)
    return Result(FIRST, second, joint)


def decision(p_a, tables):
    values = {}
    for plan in SCHEDULES:
        left, right = (tables[w][plan] for w in WIRES)
        outcome = Result(
            *(p_a * a + (1 - p_a) * b for a, b in zip(left, right, strict=True))
        )
        if direct(p_a, plan) != outcome:
            raise ArithmeticError("conditional expectation and latent paths disagree")
        values[plan] = outcome
    best = max(x.net for x in values.values())
    fixed = max(values[plan].net for plan in FIXED)
    return {
        "p_a": str(p_a),
        "optimal": [plan.code() for plan, x in values.items() if x.net == best],
        "best_by_start": {
            w: str(max(x.net for plan, x in values.items() if plan.start == w))
            for w in WIRES
        },
        "net": str(best),
        "fixed_net": str(fixed),
        "gain_over_fixed": str(best - fixed),
    }


def calibrate(tables):
    # Same hidden wiring but a fresh independent episode for the subsequent decision.
    # Only the second hit bit from the earlier episode is retained.
    old = Schedule("A", -1, 1)
    rates = [tables[w][old].second for w in WIRES]
    prior = decision(Q(1, 2), tables)
    weighted = correct_wire = mass = Q()
    cases = {}
    for label in ("success", "failure"):
        a, b = (r if label == "success" else 1 - r for r in rates)
        probability = (a + b) / 2
        post = a / (a + b)
        row = decision(post, tables)
        cases[label] = {"mass": str(probability), **row}
        weighted += probability * Q(row["net"])
        correct_wire += max(a, b) / 2
        mass += probability
    if mass != 1:
        raise ArithmeticError("incomplete calibration law")
    gain = weighted - Q(prior["net"])
    cost = 2 * FEE
    return {
        "without_history": prior,
        "with_history": cases,
        "wire_accuracy": str(correct_wire),
        "future_net": str(weighted),
        "gain": str(gain),
        "history_fee": str(cost),
        "first_strict_gain": cost // gain + 1 if gain > 0 else None,
    }


def audit():
    tables = {
        w: {plan: enumerate_outcomes(w, plan) for plan in SCHEDULES} for w in WIRES
    }
    if not all(x.first == FIRST for t in tables.values() for x in t.values()):
        raise ArithmeticError("unequal first marginal")
    if not all(t[plan].second == FIRST for plan in FIXED for t in tables.values()):
        raise ArithmeticError("unequal fixed-channel marginal")
    known = {w: decision(Q(int(w == "A")), tables) for w in WIRES}
    return {
        "code_order": ["first", "channel_if_negative", "channel_if_positive"],
        "fixed": [p.code() for p in FIXED],
        "fee": str(FEE),
        "policies": {
            w: {p.code(): r.record() for p, r in t.items()} for w, t in tables.items()
        },
        "known": known,
        "unknown": calibrate(tables),
        "direct_mismatches": 0,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
