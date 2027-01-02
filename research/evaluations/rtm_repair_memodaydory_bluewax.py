"""BLUEWAX. Learn whether two named readers share an error from unlabelled pairs."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm
from typing import NamedTuple

SIGNS = (1, -1)
FLIP = Q(1, 16)
JITTER = Q(1, 14)
ERROR = FLIP * (1 - JITTER) + (1 - FLIP) * JITTER
# Independent and shared readers, respectively. A common flip cancels in a pair.
MISMATCH = (2 * ERROR * (1 - ERROR), 2 * JITTER * (1 - JITTER))
STATES = ("independent", "shared")
COST = {"stop": Q(0), "B": Q(1, 128), "C": Q(1, 32)}
SIZES = (0, 4, 16, 64, 256, 1024)
NEG = Q(1, 28)


class Rule(NamedTuple):
    action: str
    positive: int
    negative: int


# Insertion order controls ties, including ties between the two signs.
RULES = tuple(
    Rule(a, p, m)
    for a in COST
    for p, m in product(SIGNS, repeat=2)
    if a != "stop" or p == m
)


def joint(shared, y, first, action, reply):
    """P(first,reply | y,shared). A stop has only a positive dummy response."""
    marginal = ERROR if first != y else 1 - ERROR
    if action == "stop":
        return marginal if reply == 1 else Q(0)
    off_diagonal = MISMATCH[int(shared and action == "B")] / 2
    return marginal - off_diagonal if reply == first else off_diagonal


def score(shared, first, rule):
    """Unconditional contribution of one first-report branch."""
    hit = mass = rare = Q(0)
    for y, reply in product(SIGNS, repeat=2):
        p = joint(shared, y, first, rule.action, reply)
        correct = y == (rule.positive if reply == 1 else rule.negative)
        rare += p * (y == -1 and correct)
        event = p * (NEG if y < 0 else 1 - NEG)
        mass += event
        hit += event * correct
    return {
        "accuracy": hit,
        "negative": rare,
        "net": hit - mass * COST[rule.action],
        **{k: mass * (k == rule.action) for k in COST},
    }


TABLE = {(i, a, r): score(i, a, r) for i in (0, 1) for a in SIGNS for r in RULES}
SCALE = lcm(*(v["net"].denominator for v in TABLE.values()))
UTILITY = {k: int(v["net"] * SCALE) for k, v in TABLE.items()}


def policy(independent, shared):
    """Posterior weights need not be normalized. The first report has the same
    marginal in both environments. The policy cannot see the second reply yet.
    """

    def choose(a):
        return max(
            RULES,
            key=lambda r: independent * UTILITY[0, a, r] + shared * UTILITY[1, a, r],
        )

    # An exact tie in structure identification goes to independent.
    return (int(shared > independent), choose(1), choose(-1))


def outcomes(actual, decision):
    guess, positive, negative = decision
    left = TABLE[actual, 1, positive]
    right = TABLE[actual, -1, negative]
    row = {key: left[key] + right[key] for key in left}
    row["identified"] = Q(guess == actual)
    assert sum(row[k] for k in COST) == 1
    assert row["net"] == row["accuracy"] - sum(
        row[k] * price for k, price in COST.items()
    )
    return row


def learned(n):
    """Sum training histories by disagreement count then by resulting policy."""
    den = lcm(*(p.denominator for p in MISMATCH))
    mismatch = tuple(int(p * den) for p in MISMATCH)
    weights = [(den - m) ** n for m in mismatch]
    groups = [Counter(), Counter()]
    for k in range(n + 1):
        decision = policy(*weights)
        ways = comb(n, k)
        for i, m in enumerate(mismatch):
            groups[i][decision] += ways * weights[i]
            if k < n:
                weights[i] = weights[i] // (den - m) * m
    assert all(sum(g.values()) == den**n for g in groups)
    return groups


def mean(actual, group):
    total = sum(group.values())
    rows = [(outcomes(actual, decision), weight) for decision, weight in group.items()]
    return {k: sum(w * r[k] for r, w in rows) / total for k in rows[0][0]}


def evaluate(n):
    groups = learned(n)
    static = (policy(1, 0), policy(0, 1))
    result = {}
    for i, name in enumerate(STATES):
        rows = {k: outcomes(i, d) for k, d in zip(STATES, static, strict=True)}
        rows["oracle"] = rows[name]
        rows["learned"] = mean(i, groups[i])
        assert all(r["net"] <= rows["oracle"]["net"] for r in rows.values())
        result[name] = rows
    avg = {
        k: {
            m: (result["independent"][k][m] + result["shared"][k][m]) / 2
            for m in result["shared"][k]
        }
        for k in result["shared"]
    }
    assert avg["learned"]["net"] >= max(avg[name]["net"] for name in STATES)
    return {**result, "mixed": avg}


def encode(value):
    # All comparisons are rational. Avoid huge power denominators in the report.
    return (
        str(value)
        if value.denominator.bit_length() <= 128
        else format(float(value), ".15g")
    )


if __name__ == "__main__":
    report = {str(n): evaluate(n) for n in SIZES}
    print(json.dumps(report, default=encode, sort_keys=True, separators=(",", ":")))
