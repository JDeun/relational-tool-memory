"""NUTCRACKER. Value of a second observation with uncertain error overlap.

A plan contains an action for each passive bit. Actions 0 and 1 stop
with A or B. Actions 2..5 buy one observation then map replies 0,1 to
AA, AB, BA or BB. This order also defines the lexical tie break.
The one-hot comparison is an algebraic routing identity, not a test of
a trained model. Only the chosen response, if purchased, is used.
"""

import json
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple

FEE = F(1, 64)
KINDS = ("independent", "overlap")
LABELS = ("A", "B", "AA", "AB", "BA", "BB")
ACTIONS = ((0,), (1,), *product((0, 1), repeat=2))
RULES = tuple(product(range(6), repeat=2))
POLICIES = (
    "passive",
    "history",
    "independent",
    "half",
    "historyHalf",
    "minimax",
    "oracle",
)


def law(prior16, error16, kind):
    """P(R=r, passive=z, paid=s) in binary lexicographic order."""
    if kind not in KINDS:
        raise ValueError("unknown error regime")
    q, a, b = F(prior16, 16), F(6, 16), F(error16, 16)
    overlap = a * b if kind == "independent" else min(a, b)
    noise = (1 - a - b + overlap, b - overlap, a - overlap, overlap)
    cells = tuple(
        (q if r else 1 - q) * noise[2 * (r ^ z) + (r ^ s)]
        for r, z, s in product((0, 1), repeat=3)
    )
    if min(cells) < 0 or sum(cells) != 1:
        raise ArithmeticError("bad source law")
    return cells


def mixture(left, right, weight=F(1, 2)):
    return tuple(
        weight * a + (1 - weight) * b for a, b in zip(left, right, strict=True)
    )


def policy(cells, passive=False):
    """Compare the two values in joint mass units for each passive stratum."""
    rule = []
    for z in (0, 1):
        a, b = (cells[4 * r + 2 * z : 4 * r + 2 * z + 2] for r in (0, 1))
        stop = int(sum(b) > sum(a))
        mass = sum(a) + sum(b)
        buy = sum(max(x, y) for x, y in zip(a, b, strict=True)) - FEE * mass
        if passive or buy <= max(sum(a), sum(b)):
            rule.append(stop)
        else:
            rule.append(2 + 2 * int(b[0] > a[0]) + int(b[1] > a[1]))
    return tuple(rule)


class Outcome(NamedTuple):
    hits: F
    paid: F
    changed: F
    fixed: F
    lost: F

    @property
    def net(self):
        return self.hits - self.paid * FEE


def evaluate(cells, rule, initial):
    hits = paid = changed = fixed = lost = F(0)
    for (r, z, s), mass in zip(product((0, 1), repeat=3), cells, strict=True):
        action = ACTIONS[rule[z]]
        inspect = len(action) == 2
        role = action[s if inspect else 0]
        # Independent dispatch for direct lookup and a one-hot write.
        direct = LABELS[rule[z]][s if inspect else 0]
        state = (1 - role, role)
        for commands in ((0, 1), (1, 0)):
            answer = state[0] * commands[0] + state[1] * commands[1]
            if answer != commands["AB".index(direct)] or (answer == commands[r]) != (
                role == r
            ):
                raise ArithmeticError("one-hot and direct answer disagree")
        hits += mass * (role == r)
        paid += mass * inspect
        if role != initial[z]:
            changed += mass
            if role == r:
                fixed += mass
            else:
                lost += mass
    return Outcome(hits, paid, changed, fixed, lost)


def solve(q, e):
    laws = tuple(law(q, e, k) for k in KINDS)
    initial = policy(laws[0], passive=True)
    if initial != policy(laws[1], passive=True):
        raise ArithmeticError("passive marginal changed")
    tables = [
        {rule: evaluate(cells, rule, initial) for rule in RULES} for cells in laws
    ]
    optima = tuple(max(v.net for v in table.values()) for table in tables)
    if any(
        t[policy(cells)].net != best
        for t, cells, best in zip(tables, laws, optima, strict=True)
    ):
        raise ArithmeticError("Bayes rule disagrees with deterministic search")

    def key(rule):
        a, b = (t[rule] for t in tables)
        losses = optima[0] - a.net, optima[1] - b.net
        return max(losses), sum(losses), a.paid + b.paid, rule

    return laws, tables, optima, min(RULES, key=key)


def conditions(q, e):
    laws, tables, optima, minimax = solve(q, e)
    for past, actual in product((0, 1), repeat=2):
        choices = {
            "passive": policy(laws[0], passive=True),
            "history": policy(laws[past]),
            "independent": policy(laws[0]),
            "half": policy(mixture(*laws)),
            "historyHalf": policy(mixture(laws[past], laws[0])),
            "minimax": minimax,
            "oracle": policy(laws[actual]),
        }
        table = tables[actual]
        base = table[choices["passive"]]
        outcomes = {}
        for name, rule in choices.items():
            result = table[rule]
            if (
                result.hits - base.hits != result.fixed - result.lost
                or result.fixed + result.lost != result.changed
            ):
                raise ArithmeticError("direction accounting failed")
            outcomes[name] = {
                "rule": [LABELS[i] for i in rule],
                "net": result.net,
                "gain": result.net - base.net,
                "regret": optima[actual] - result.net,
                **result._asdict(),
            }
        yield {
            "priorB": F(q, 16),
            "paidError": F(e, 16),
            "past": KINDS[past],
            "actual": KINDS[actual],
            "regime": "retained" if past == actual else "reversed",
            "outcomes": outcomes,
        }


def summarize(rows):
    result = {}
    for name in POLICIES:
        cases = [r["outcomes"][name] for r in rows]
        worst = max(range(len(rows)), key=lambda i: cases[i]["regret"])
        result[name] = {
            "positive": sum(v["gain"] > 0 for v in cases),
            "zero": sum(v["gain"] == 0 for v in cases),
            "negative": sum(v["gain"] < 0 for v in cases),
            "means": {
                k: sum(v[k] for v in cases) / len(rows)
                for k in ("net", "gain", "regret", *Outcome._fields)
            },
            "maxRegret": cases[worst]["regret"],
            "worstCase": {
                k: rows[worst][k] for k in ("priorB", "paidError", "past", "actual")
            },
        }
    return {"conditions": len(rows), "policies": result}


def study():
    rows = [
        row
        for q, e in product((4, 6, 10, 12), (1, 6, 10, 15))
        for row in conditions(q, e)
    ]
    if len(RULES) != 36 or len(rows) != 64:
        raise ArithmeticError("incomplete grid")
    return {
        "summary": {
            "conditions": len(rows),
            "rules": len(RULES),
            "directAgreement": True,
            **{
                k: summarize([row for row in rows if row["regime"] == k])
                for k in ("retained", "reversed")
            },
        },
        "rows": rows,
        "cost": FEE,
        "actionOrder": LABELS,
        "note": (
            "Half mixes the independent and maximal-overlap laws equally. HistoryHalf additionally "
            "checks half shrinkage from the past law to independence. Minimax is common to both "
            "past types since its two possible current laws are identical sets. Changed, fixed and "
            "lost are probability masses versus the passive choice. Conditions have equal weight. "
            "Only information value is tested. Both opposite command assignments are checked."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
