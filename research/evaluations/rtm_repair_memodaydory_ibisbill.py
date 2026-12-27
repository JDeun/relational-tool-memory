"""IBISBILL. Binary information value and the scope of early stopping.

Let m=E[Y], r=E[YZ] with Y,Z in {-1,+1}. For response z the signed
joint mass is (m+zr)/2. Decide positive only for strictly positive mass.
The best expected hit probability after observing Z is
1/2 + (|m+r|+|m-r|)/4 = (1+max(|m|,|r|))/2.
Source is selected iff |r_source| > |m|+2c and |r_source| is at least
each competing absolute cross moment. This does not require independent
Y and Z. The formulas for r below do require the stated observation law.

If both finish endpoint means are positive, or both are nonpositive,
every posterior mixture has the same tie-broken answer. Thus no paid
measurement of source or commands helps. Conversely both deterministic
commands are attainable even at fixed q. Different tie-broken endpoint
signs preclude one exact constant decision for all unseen commands.
Weak same-side nonnegative endpoints with a single zero still permit
an optimal constant positive answer in utility, but may change tie
decisions. Stopping on a fully specified instance does not by itself
certify that command estimates can be omitted. A certificate preserves
the selected policy and its achieved value, not a numerical probability
computed without knowing the command distribution.
"""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod
from typing import NamedTuple

SIGNS = (-1, 1)
NAMES = ("stop", "source", "A", "B")
COST = Q(1, 64)
GRID = tuple(Q(i, 4) for i in range(5))
ERROR = (Q(1, 16), Q(1, 8), Q(1, 8))


class Rule(NamedTuple):
    signs: tuple
    hits: Q
    utility: Q


def sign(value):
    return 1 if value > 0 else -1


def moment_rule(m, r=None):
    if r is None:
        hits = (1 + abs(m)) / 2
        return Rule((sign(m),), hits, hits)
    hits = (1 + max(abs(m), abs(r))) / 2
    return Rule(tuple(sign(m + z * r) for z in SIGNS), hits, hits - COST)


def moments(point):
    q, a, b, u, v = point
    off, on = 2 * u - 1, 2 * v - 1
    left, right = off + a * (on - off), off + b * (on - off)
    m = (1 - q) * left + q * right
    raw = (
        q * right - (1 - q) * left,
        (1 - q) * (a * on - (1 - a) * off) + q * (2 * a - 1) * right,
        q * (b * on - (1 - b) * off) + (1 - q) * (2 * b - 1) * left,
    )
    return m, tuple((1 - 2 * e) * x for e, x in zip(ERROR, raw, strict=True))


def expanded(point, sensors=((0, 1), (1, 2), (2, 2))):
    """Enumerate five independent sign bits and noisy responses.

    Each sensor is a latent index and a number of errors per 16. No use
    of the moment identity when choosing the sign for a response.
    """
    params = [x.as_integer_ratio() for x in point]
    den = prod(d for _, d in params)
    mass = [0, 0]
    tables = [[0] * 4 for _ in sensors]
    for bits in product((0, 1), repeat=5):
        prob = prod(
            num if b else d - num for b, (num, d) in zip(bits, params, strict=True)
        )
        if not prob:
            continue
        source, a, b, off, on = bits
        y = (off, on)[(a, b)[source]]
        mass[y] += prob
        for k, (idx, errors) in enumerate(sensors):
            latent = bits[idx]
            tables[k][2 * latent + y] += (16 - errors) * prob
            tables[k][2 * (1 - latent) + y] += errors * prob
    assert sum(mass) == den
    hits = Q(max(mass), den)
    rules = [Rule((sign(mass[1] - mass[0]),), hits, hits)]
    for nn, np, pn, pp in tables:
        assert nn + np + pn + pp == 16 * den
        hits = Q(max(nn, np) + max(pn, pp), 16 * den)
        rules.append(Rule((sign(np - nn), sign(pp - pn)), hits, hits - COST))
    return tuple(rules)


def choose(rules):
    return max(range(len(rules)), key=lambda j: rules[j].utility)


def finish_example():
    """Observe the negative-input finish bit itself with error 1/16."""
    point = (Q(1, 2),) * 3 + (Q(3, 4),) * 2
    stop, active = expanded(point, ((3, 1),))
    cross = (1 - 2 * Q(1, 16)) * (1 + Q(1, 2) ** 2) / 2
    assert active == moment_rule(Q(1, 2), cross)
    assert active.utility > stop.utility and active.signs == SIGNS
    return {
        "point": point,
        "read": "off",
        "error": Q(1, 16),
        "cross": cross,
        "stop": stop._asdict(),
        "active": active._asdict(),
        "gain": active.utility - stop.utility,
    }


def same_stop(rows):
    return (
        all(action == 0 for action, _ in rows)
        and len({answer for _, answer in rows}) == 1
    )


def study():
    counts = Counter()
    checks = defaultdict(list)
    examples = {}
    totals = Counter()
    choices = Counter()
    detail = defaultdict(Counter)
    for point in product(GRID, repeat=5):
        q, a, b, u, v = point
        m, cross = moments(point)
        rules = (moment_rule(m),) + tuple(moment_rule(m, x) for x in cross)
        oracle = expanded(point)
        assert rules == oracle
        chosen = choose(rules)
        best = rules[chosen]
        assert chosen == choose(oracle)
        use_source = abs(cross[0]) > abs(m) + 2 * COST and abs(cross[0]) >= max(
            map(abs, cross[1:])
        )
        assert (chosen == 1) == use_source
        choices[NAMES[chosen]] += 1
        totals["hits"] += best.hits
        totals["calls"] += int(chosen != 0)
        totals["utility"] += best.utility
        totals["increment"] += best.utility - rules[0].utility
        same = sign(2 * u - 1) == sign(2 * v - 1)
        weak = (2 * u - 1) * (2 * v - 1) >= 0
        opposite = not weak
        row = (chosen, best.signs)
        for name, key in (
            ("finish_only", (u, v)),
            ("finish_and_source", (q, u, v)),
            ("finish_source_A", (q, u, v, a)),
            ("finish_source_B", (q, u, v, b)),
        ):
            checks[name, key].append(row)
        stats = detail[u, v]
        stats["points"] += 1
        stats["stop"] += int(chosen == 0)
        stats["positive_stop"] += int(chosen == 0 and best.signs == (1,))
        stats["source"] += int(chosen == 1)
        counts["points"] += 1
        counts["zero_mean"] += int(m == 0)
        counts["zero_response_mass_difference"] += sum(
            m + z * r == 0 for r in cross for z in SIGNS
        )
        counts["weak_same_side"] += int(weak)
        counts["same_tie_broken_sign"] += int(same)
        counts["same_strict_side"] += int((2 * u - 1) * (2 * v - 1) > 0)
        counts["strict_opposite_stop"] += int(opposite and chosen == 0)
        counts["strict_opposite_call"] += int(opposite and chosen != 0)
        counts["stop_outside_tie_broken_gate"] += int(not same and chosen == 0)
        counts["stop_outside_strict_gate"] += int(
            (2 * u - 1) * (2 * v - 1) <= 0 and chosen == 0
        )
        counts["source_strict_best"] += int(
            chosen == 1 and all(best.utility > rules[j].utility for j in (0, 2, 3))
        )
        if same:
            assert chosen == 0 and all(
                set(rule.signs) == {sign(2 * u - 1)} for rule in rules
            )
        if weak:
            fixed = 1 if max(u, v) > Q(1, 2) else -1
            assert chosen == 0 and best.utility == (1 + fixed * m) / 2
            counts["weak_gate_fixed_answer_disagreement"] += int(best.signs != (fixed,))
        for label, condition in (
            (
                "source_strict",
                chosen == 1 and all(best.utility > rules[j].utility for j in (0, 2, 3)),
            ),
            (
                "opposite_but_stop",
                opposite and chosen == 0 and 0 < min(q, a, b) and max(q, a, b) < 1,
            ),
            ("weak_tie", weak and not same and m == 0),
        ):
            if condition and label not in examples:
                examples[label] = {
                    "point": point,
                    "m": m,
                    "cross": cross,
                    "selected": NAMES[chosen],
                    "rules": [r._asdict() for r in rules],
                }
    groups = defaultdict(Counter)
    for (name, key), rows in checks.items():
        valid = same_stop(rows)
        stat = groups[name]
        stat["groups"] += 1
        stat["constant_groups"] += int(valid)
        stat["constant_points"] += len(rows) * int(valid)
        stat["all_stop_but_mixed_sign_groups"] += int(
            not valid and all(act == 0 for act, _ in rows)
        )
        stat["stops_outside_constant_groups"] += sum(act == 0 for act, _ in rows) * int(
            not valid
        )
        if name in ("finish_only", "finish_and_source"):
            u, v = key[-2:]
            assert valid == (sign(2 * u - 1) == sign(2 * v - 1))
    n = counts["points"]
    assert n == 5**5 and sum(choices.values()) == n
    assert totals["utility"] == totals["hits"] - COST * totals["calls"]
    assert groups["finish_only"]["constant_points"] == counts["same_tie_broken_sign"]
    return {
        "proof": __doc__,
        "price": COST,
        "errors": ERROR,
        "counts": dict(counts),
        "all_rules_verified": 4 * n,
        "all_decision_signs_verified": 7 * n,
        "mismatches": 0,
        "actions": dict(choices),
        "averages": {k: Q(v, n) for k, v in totals.items()},
        "omission_certificates": dict(groups),
        "finish_grid": [
            {"u": u, "v": v, **stats} for (u, v), stats in sorted(detail.items())
        ],
        "examples": examples,
        "finish_signal_counterexample": finish_example(),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
