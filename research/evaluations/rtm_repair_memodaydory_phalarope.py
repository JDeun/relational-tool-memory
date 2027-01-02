"""PHALAROPE. Source information versus final-answer value with noisy readings.

The source, two fair independent commands and independent command errors
are independent before the inspection. The report depends on source only.
Inspection is purchased without access to the report or command readings.

Write w[r] for the joint mass of a branch and source r. Choosing the
observed command from source j has unconditional hit contribution
    (w[0]+w[1])/2 + w[j]*(1-2*error[j])/2.
The two observed commands have equal marginal chances in every branch.
Given their readings, the signed answer mass is proportional to the sum
of their signs weighted by w[r]*(1-2*error[r]). If readings agree, the
answer is common. Otherwise the larger weighted source is Bayes optimal.
Ties select the reading from A. The source-only reader omits the error
factors. For a shared error e, both gains before cost are exactly
(1-2*e) times half the gain in source identification.

Probabilities entering the experiment use eighths. Joint source masses
use 64ths. All hit, utility and regret comparisons use 1024ths.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

BITS = (0, 1)
PAIRS = tuple(product(BITS, repeat=2))
UNIT = 1024
COST = UNIT // 64
READERS = ("source", "aware")
RULES = ("half", "discounted")


@cache
def hidden(errors):
    """Enumerate true commands and both errors, conditioned on each source.

    Return cells [source][observed A,B][true answer] in units of 1/256.
    This computation does not use the weighted source formula.
    """
    cell = [[[0, 0] for _ in PAIRS] for _ in BITS]
    for a, b in PAIRS:
        for i, j in PAIRS:
            mass = (errors[0] if i else 8 - errors[0]) * (
                errors[1] if j else 8 - errors[1]
            )
            index = 2 * (a ^ i) + (b ^ j)
            for r, answer in enumerate((a, b)):
                cell[r][index][answer] += mass
    if any(sum(pair) != 64 for row in cell for pair in row):
        raise ArithmeticError("Readings are not uniform")
    return cell


def choose(weights, errors):
    return int(weights[1] * (8 - 2 * errors[1]) > weights[0] * (8 - 2 * errors[0]))


def verify(weights, errors):
    """Cross-check each observed pair and the branch total by direct masses."""
    source = choose(weights, (0, 0))
    aware = choose(weights, errors)
    picks = (source, aware)
    cell = hidden(errors)
    realized = [0, 0]
    for i, pair in enumerate(PAIRS):
        mass = [weights[0] * cell[0][i][y] + weights[1] * cell[1][i][y] for y in BITS]
        if mass[pair[aware]] != max(mass):
            raise ArithmeticError("Dominated conditional answer")
        for j, selected in enumerate(picks):
            realized[j] += mass[pair[selected]]
    hits = tuple(8 * sum(weights) + weights[r] * (8 - 2 * errors[r]) for r in picks)
    # Raw joint masses have denominator 64*256, sixteen times UNIT.
    if any(
        observed != 16 * score for observed, score in zip(realized, hits, strict=True)
    ):
        raise ArithmeticError("Reading accuracy disagrees with hidden outcomes")
    return picks, hits


def evaluate(q, s0, s1, a, b):
    """Inputs are numerators over eight. Return both frozen readers."""
    if any(type(v) is not int or not 1 <= v <= 7 for v in (q, s0, s1)) or any(
        type(v) is not int or not 0 <= v <= 3 for v in (a, b)
    ):
        raise ValueError("Expected integer rate numerators")
    no = ((8 - q) * 8, q * 8)
    zero = ((8 - q) * (8 - s0), q * (8 - s1))
    one = ((8 - q) * s0, q * s1)
    source_gain = max(zero) + max(one) - max(no)
    # Half of source gain, and three quarters of that, before cost.
    proxies = {"half": 8 * source_gain, "discounted": 6 * source_gain}
    actions = {rule: proxy > COST for rule, proxy in proxies.items()}
    checks = [verify(w, (a, b)) for w in (no, zero, one)]
    result = {}
    for i, name in enumerate(READERS):
        start, left, right = (z[1][i] for z in checks)
        gross = left + right - start
        if a == b and gross != (8 - 2 * a) * source_gain:
            raise ArithmeticError("Equal-error attenuation failed")
        result[name] = {
            "routes": tuple(z[0][i] for z in checks),
            "before": start,
            "after": left + right,
            "gross": gross,
            "net": gross - COST,
        }
    if source_gain < 0 or result["aware"]["gross"] < 0:
        raise ArithmeticError("Bayes observer can always ignore the report")
    return {
        "rates8": (q, s0, s1, a, b),
        "sourceGain64": source_gain,
        "proxy": proxies,
        "buy": actions,
        "readers": result,
    }


def loss(row, reader, rule):
    """Against the best purchase decision with this same fixed reader."""
    net = row["readers"][reader]["net"]
    return max(0, net) - int(row["buy"][rule]) * net


def example(row, reader, rule):
    view = row["readers"][reader]
    return {
        "rates8": row["rates8"],
        "routes": view["routes"],
        "buy": row["buy"][rule],
        "sourceGain": Q(row["sourceGain64"], 64),
        "proxyBeforeCost": Q(row["proxy"][rule], UNIT),
        "before": Q(view["before"], UNIT),
        "after": Q(view["after"], UNIT),
        "net": Q(view["net"], UNIT),
        "regret": Q(loss(row, reader, rule), UNIT),
    }


def summarize(rows, reader, rule):
    buying = [r for r in rows if r["buy"][rule]]
    missed = [r for r in rows if not r["buy"][rule] and r["readers"][reader]["net"] > 0]
    harmful = [r for r in buying if r["readers"][reader]["net"] < 0]

    def worst(group):
        if not group:
            return None
        return example(max(group, key=lambda r: loss(r, reader, rule)), reader, rule)

    report = {
        "calls": len(buying),
        "proxyTies": sum(r["proxy"][rule] == COST for r in rows),
        "positiveOpportunities": sum(r["readers"][reader]["net"] > 0 for r in rows),
        "missed": len(missed),
        "harmful": len(harmful),
        "paidTies": sum(r["readers"][reader]["net"] == 0 for r in buying),
        "paidFewerHits": sum(r["readers"][reader]["gross"] < 0 for r in buying),
        "maxRegret": Q(max(loss(r, reader, rule) for r in rows), UNIT),
        "meanRegret": Q(sum(loss(r, reader, rule) for r in rows), UNIT * len(rows)),
        "worstMiss": worst(missed),
        "worstPurchase": worst(harmful),
    }
    if sum(loss(r, reader, rule) > 0 for r in rows) != len(missed) + len(harmful):
        raise ArithmeticError("Regret decomposition failed")
    return report


def study():
    rows = [
        evaluate(*v)
        for v in product(range(1, 8), range(1, 8), range(1, 8), range(4), range(4))
    ]
    equal = [r for r in rows if r["rates8"][3] == r["rates8"][4]]

    def table(group):
        return {
            reader: {rule: summarize(group, reader, rule) for rule in RULES}
            for reader in READERS
        }

    summary = {
        "conditions": len(rows),
        "equalErrors": len(equal),
        "attenuationVerified": 2 * len(equal),
        "branchChecks": 3 * len(rows),
        "all": table(rows),
        "sameError": table(equal),
        "awareOpportunityWithoutSourceGain": sum(
            not row["sourceGain64"] and row["readers"]["aware"]["net"] > 0
            for row in rows
        ),
        "sourceReaderLosesHits": sum(
            row["readers"]["source"]["gross"] < 0 for row in rows
        ),
    }
    # Compact exact rows. The tuple order is the lexicographic grid order.
    return {
        "summary": summary,
        "cost": Q(COST, UNIT),
        "columns": [
            "q8",
            "s0_8",
            "s1_8",
            "errorA8",
            "errorB8",
            "sourceGain64",
            "sourceNet1024",
            "awareNet1024",
            "buyHalf",
            "buyDiscounted",
        ],
        "rows": [
            [
                *r["rates8"],
                r["sourceGain64"],
                *(r["readers"][k]["net"] for k in READERS),
                *(r["buy"][k] for k in RULES),
            ]
            for r in rows
        ],
        "note": "Rates8 are q, P(S=1|A), P(S=1|B), error A, error B as numerators over eight. Routes are choices before, on zero, on one. Zero denotes A. Regret is for the same reader. Equal weighting is descriptive.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
