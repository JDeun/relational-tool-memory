"""SHRIMP. Discover a conditional wiring from paid actions and signed final hits."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from math import prod
from typing import NamedTuple

SIGNS = (-1, 1)
FIELDS = "xwazb"
ROWS = tuple(product(SIGNS, repeat=5))
BASIS = tuple(i for size in range(6) for i in combinations(range(5), size))
PAIRS = tuple(product(SIGNS, repeat=2))
PLANS = tuple(product(SIGNS, repeat=3))  # first, second after minus, second after plus


class Wire(NamedTuple):
    s: int
    t: int
    d: int

    def label(self):
        return (
            ("+" if self.s == 1 else "-") + ("+" if self.t == 1 else "-") + str(self.d)
        )


def correct(actual, reference, accuracy):
    return accuracy if actual == reference else 1 - accuracy


def terminal(wire, row):
    """Joint masses of the observed row and (final report, hit sign).

    A and B here are hidden signs. Only the selected reports are generated.
    """
    x, w, a, z, b = row
    mass = dict.fromkeys(PAIRS, Q())
    for left, right, signal, target in product(SIGNS, repeat=4):
        prob = Q(1, 64)  # four independent hidden signs and two randomized actions
        prob *= correct(x, wire.s * left, Q(13, 16))
        prob *= correct(w, wire.t * right, Q(7, 8))
        prob *= correct(z, signal, Q(29, 32) if a == left else Q(1, 2))
        rate = Q(15, 16) if b == right * signal * a**wire.d else Q(1, 2)
        for y in SIGNS:
            mass[y, y * target] += prob * correct(y, target, rate)
    return mass


def reward(cells):
    """Integrate out the final report. No hidden labels or alternative responses."""
    total = sum(cells.values())
    return sum(d * p for (_, d), p in cells.items()) / total


def term(row, subset):
    return prod(row[j] for j in subset)


def transform(table):
    if set(table) != set(ROWS):
        raise ValueError("incomplete randomized action support")
    return {
        i: sum(term(row, i) * y for row, y in table.items()) / len(ROWS) for i in BASIS
    }


def reconstruct(coef):
    return {row: sum(v * term(row, i) for i, v in coef.items()) for row in ROWS}


def discover(coef):
    """Decode the two interactions by their support and relative signs."""
    terms = sorted(
        (i for i, v in coef.items() if i and v),
        key=lambda i: abs(coef[i]),
        reverse=True,
    )
    if len(terms) != 2:
        raise ValueError("expected two interactions")
    primary, secondary = terms
    d = int(2 in primary)
    if set(primary) != {1, 3, 4} | ({2} if d else set()) or set(secondary) != (
        set(primary) ^ {0, 2}
    ):
        raise ValueError("unexpected interaction support")
    sign = 1 if coef[primary] > 0 else -1
    return Wire(sign * (1 if coef[secondary] > 0 else -1), sign, d)


def analytic(wire, row):
    x, w, a, z, b = row
    return Q(7, 16) * (
        1
        + Q(13, 32)
        * Q(3, 4)
        * wire.t
        * b
        * z
        * w
        * a**wire.d
        * (1 + Q(5, 8) * wire.s * a * x)
    )


def utility(table, x, w, plan):
    # Both possible observed z have probability 1/2 under either paid action.
    a, low, high = plan
    return Q(1, 2) + (table[x, w, a, -1, low] + table[x, w, a, 1, high]) / 4


def optimize(table):
    values = {}
    for x, w in PAIRS:
        scores = {plan: utility(table, x, w, plan) for plan in PLANS}
        value = max(scores.values())
        winners = [p for p, v in scores.items() if v == value]
        if len(winners) != 1:
            raise ArithmeticError("ambiguous optimal policy")
        values[x, w] = (winners[0], value)
    return {k: v[0] for k, v in values.items()}, sum(v[1] for v in values.values()) / 4


def policy(wire):
    result = {}
    for x, w in PAIRS:
        a = wire.s * x
        positive = wire.t * w * a**wire.d
        result[x, w] = (a, -positive, positive)
    return result


def signature(observed, action):
    # Conditional law of the actually purchased record under forced a.
    return tuple(2 * observed[r][k] for r in ROWS if r[2] == action for k in PAIRS)


def audit_wire(wire):
    joint = {r: terminal(wire, r) for r in ROWS}
    if any(sum(p.values()) != Q(1, 32) for p in joint.values()):
        raise ArithmeticError("nonuniform reports or missing probability")
    table = {r: reward(v) for r, v in joint.items()}
    coef = transform(table)
    found = discover(coef)
    learned = reconstruct(coef)
    choices, best = optimize(learned)
    direct, value = optimize(table)
    if learned != table or any(analytic(wire, row) != v for row, v in table.items()):
        raise ArithmeticError("analytic or polynomial mismatch")
    if found != wire or choices != direct or policy(found) != direct or best != value:
        raise ArithmeticError("wiring or action mismatch")
    fixed = [
        sum(utility(table, x, w, (a, b, b)) for x, w in PAIRS) / 4 for a, b in PAIRS
    ]
    first_only = [
        sum(
            max(utility(table, x, w, (a, low, high)) for low, high in PAIRS)
            for x, w in PAIRS
        )
        / 4
        for a in SIGNS
    ]
    result = {
        "decoded": found.label(),
        "nonzero": {
            "".join(FIELDS[j] for j in i) or "1": str(v) for i, v in coef.items() if v
        },
        "adaptive": str(best),
        "direct": str(value),
        "fixed": list(map(str, fixed)),
        "fixed_first_adaptive_second": list(map(str, first_only)),
        "plans": [choices[k] for k in PAIRS],
    }
    return (signature(joint, 1), signature(joint, -1)), choices, result


def audit():
    classes = defaultdict(list)
    seen = set()
    plans = {}
    rows = {}
    for s, t, d in product(SIGNS, SIGNS, (0, 1)):
        wire = Wire(s, t, d)
        sig, choices, summary = audit_wire(wire)
        classes[sig[0]].append(wire.label())
        seen.add(sig)
        plans[wire.label()] = choices
        rows[wire.label()] = summary
    if len(seen) != 8 or len(classes) != 4:
        raise ArithmeticError("identification mismatch")
    aliases = []
    for labels in classes.values():
        left, right = labels
        diff = sum(
            plans[left][k][j] != plans[right][k][j] for k in PAIRS for j in (1, 2)
        )
        if diff == 0:
            raise ArithmeticError("aliased policies agree")
        aliases.append({"wires": labels, "different_second_actions": diff})
    return {
        "basis_size": len(BASIS),
        "rows_per_wire": len(ROWS),
        "wires": rows,
        "xw_and_fixed_ab_order": PAIRS,
        "plan_order": ["a", "b_if_z_negative", "b_if_z_positive"],
        "positive_only_aliases": aliases,
        "two_action_classes": len(seen),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
