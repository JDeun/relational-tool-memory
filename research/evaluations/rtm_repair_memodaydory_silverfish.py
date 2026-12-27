"""SILVERFISH. How repeated measurements compete with a more reliable device.

For n+ positive and n- negative reports, both conditional likelihoods contain
a common factor 7^min(n+,n-)/8^(n++n-). The remaining odds for L=+ are
F_q(d)=((1-q)7^d+q)/(q 7^d+1-q), d=n+-n-. Conditional independence of
devices multiplies these odds. For 0<q<1/2, log F_q is odd, strictly
increasing and bounded above by log((1-q)/q). Therefore with two equally
reliable devices its summed sign is exactly the sign of d0+d1, including
ties. With unequal rates and opposite majorities, compare F_q0(|d0|) and
F_q1(|d1|). If the second exceeds (1-q0)/q0, no finite first report
surplus can overturn it. The iid redraw shortcut instead uses F_q(1)^d,
so its odds are unbounded. With a fair prior one device alone cannot make
its preferred polarity more probable than 1-q, even with unanimous reports.
A true optimal decoder can ignore additional observations, hence expected
accuracy cannot decrease when the number of readings increases.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb

CASES = ((Q(1, 4), Q(1, 4)), (Q(1, 4), Q(1, 16)))
LENGTHS = (1, 3, 5, 9, 17, 33)
METHODS = ("sum", "prior_vote", "prior_neutral", "iid", "map")
GROUPS = ("agree", "conflict", "second_tie")


def sign(x):
    return 1 if x >= 0 else -1


@cache
def odds(q, d):
    if d < 0:
        return 1 / odds(q, -d)
    a, b = q.numerator, q.denominator
    power = 7**d
    return Q((b - a) * power + a, a * power + b - a)


def posterior(rates, diffs):
    ratio = odds(rates[0], diffs[0]) * odds(rates[1], diffs[1])
    return ratio / (1 + ratio)


def weighted(rates, diffs, mode):
    # Exponentiating a sum of log odds avoids numerical ties.
    ratio = Q(1)
    for q, d in zip(rates, diffs, strict=True):
        if mode == "iid":
            ratio *= odds(q, 1) ** d
        else:
            vote = 0 if mode == "prior_neutral" and d == 0 else sign(d)
            ratio *= ((1 - q) / q) ** vote
    return sign(ratio - 1)


def answers(rates, diffs):
    return {
        "sum": sign(sum(diffs)),
        "prior_vote": weighted(rates, diffs, "prior_vote"),
        "prior_neutral": weighted(rates, diffs, "prior_neutral"),
        "iid": weighted(rates, diffs, "iid"),
        "map": sign(2 * posterior(rates, diffs) - 1),
    }


def masses(q, n, k):
    # Integer conditional count likelihoods in (+,-) order, denominator b*8^n.
    a, b = q.numerator, q.denominator
    good, bad = 7**k, 7 ** (n - k)
    c = comb(n, k)
    return c * ((b - a) * good + a * bad), c * ((b - a) * bad + a * good)


def subgroup(diffs):
    x, y = diffs
    if y == 0:
        return "second_tie"
    return "agree" if x * y > 0 else "conflict"


def statistics(rates, n):
    """Integer integration over both devices' count histograms, with L uniform."""
    den = 2 * rates[0].denominator * rates[1].denominator * 8 ** (n + 2)
    rows = {name: Counter() for name in ("all", *GROUPS)}
    for i, j in product(range(n + 1), range(3)):
        diffs = (2 * i - n, 2 * j - 2)
        x, y = masses(rates[0], n, i)
        u, v = masses(rates[1], 2, j)
        plus, minus = x * u, y * v
        total = plus + minus
        if posterior(rates, diffs) != Q(plus, total):
            raise ArithmeticError("count posterior disagrees with likelihood ratio")
        labels = answers(rates, diffs)
        for group in ("all", subgroup(diffs)):
            row = rows[group]
            row["mass"] += total
            for method, prediction in labels.items():
                row[method] += plus if prediction == 1 else minus
                if prediction != labels["map"]:
                    row[method + "_fixed"] += max(plus, minus)
                    row[method + "_lost"] += min(plus, minus)
    if rows["all"]["mass"] != den or sum(rows[g]["mass"] for g in GROUPS) != den:
        raise ArithmeticError("missing count mass")
    out = {}
    for name, row in rows.items():
        mass = row["mass"]
        if not mass:
            continue
        values = {}
        for method in METHODS:
            fixed, lost = row[method + "_fixed"], row[method + "_lost"]
            gap = row["map"] - row[method]
            if fixed - lost != gap or gap < 0:
                raise ArithmeticError("incorrect decision comparison")
            values[method] = {
                "accuracy": Q(row[method], mass),
                "map_gain": Q(gap, mass),
                "fixed": Q(fixed, mass),
                "lost": Q(lost, mass),
            }
        out[name] = {"probability": Q(mass, den), "conditional": values}
    return out


def grid(rates):
    offsets = range(-8, 9)
    table = []
    disagree = 0
    for d in offsets:
        row = []
        for e in offsets:
            value = posterior(rates, (d, e))
            label = sign(2 * value - 1)
            if label != sign(d + e):
                disagree += 1
            if rates[0] == rates[1] and label != sign(d + e):
                raise ArithmeticError("equal devices must reproduce pooled voting")
            if (
                e
                and odds(rates[1], abs(e)) > (1 - rates[0]) / rates[0]
                and label != sign(e)
            ):
                raise ArithmeticError("weaker device exceeded its evidence ceiling")
            row.append(value)
        table.append(row)
    return {"range": [-8, 8], "p_positive": table, "sum_disagreements": disagree}


def boundary(rates, second_count):
    q, r = rates
    # A strict wrong override means first-device iid odds exceed the second,
    # even though the first-device true likelihood ratio is smaller.
    a = odds(q, 1)
    b = odds(r, 1) ** second_count
    if a <= 1:
        raise ValueError("first device must be informative")
    k = 1
    while a**k <= b:
        k += 1
    odd = k if k % 2 else k + 1
    return {
        "second_positive_surplus": second_count,
        "true_second_odds": odds(r, second_count),
        "first_odds_ceiling": (1 - q) / q,
        "unbeatable_by_first": odds(r, second_count) >= (1 - q) / q,
        "iid_first_strict_override": k,
        "iid_first_odd_strict_override": odd,
        "wrong_at_odd_override": odds(q, odd) < odds(r, second_count),
        "at_negative_first_surplus": -odd,
        "labels": answers(rates, (-odd, second_count)),
    }


def study(rates):
    detailed = statistics(rates, 3)
    sequence = []
    drops = []
    for n in LENGTHS:
        data = (detailed if n == 3 else statistics(rates, n))["all"]["conditional"]
        scores = {k: data[k]["accuracy"] for k in ("sum", "iid", "map")}
        if sequence:
            prev = sequence[-1]
            if scores["map"] < prev["map"]:
                raise ArithmeticError("more information reduced optimal accuracy")
            for name in ("sum", "iid"):
                if scores[name] < prev[name]:
                    drops.append(
                        {
                            "method": name,
                            "from": prev["n"],
                            "to": n,
                            "decrease": prev[name] - scores[name],
                        }
                    )
        sequence.append({"n": n, **scores})
    return {
        "inversion": rates,
        "single_device_confidence_ceiling": [1 - q for q in rates],
        "posterior_grid": grid(rates),
        "three_and_two": detailed,
        "first_count": sequence,
        "decreases": drops,
        "conflicts": [boundary(rates, n) for n in (1, 2)],
    }


def audit():
    return {
        "cases": [study(r) for r in CASES],
        "proof": __doc__,
        "note": "Grid rows and columns are device 0 and 1 signed count differences, ascending. Group metrics are conditional on membership. Fixed and lost go from the named rule to MAP. prior_vote assigns a positive vote to ties, prior_neutral drops tied device votes. All final ties are positive.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )
