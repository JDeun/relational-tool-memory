"""SCOTER. Exact cost of estimating a source check after one passive report.

In the source-sensitive stratum the answer is R or its known complement.
Relabeling the two answers preserves utility. Rules predict R. A one-bit
string stops. A two-bit string gives decisions for S=0 and S=1 in order.
Ties favor stopping, then prediction zero. Both readings are conditionally
independent given R. The passive channel and prior are known throughout.
"""

import json
from fractions import Fraction as Q
from itertools import product

PRIORS = (4, 6, 10, 12)
RATES = (1, 6, 10, 15)
PRICE = Q(1, 64)
RULES = ("0", "1", "00", "01", "10", "11")
METHODS = (
    "passive",
    "oracle",
    "estimated",
    "ignoreWeakNegative",
    "robust",
    "robustGrid",
)
MEASURES = ("calls", "hits", "utility", "regret", "selection", "interpretation")


def neighbors(n):
    return tuple(x for x in (n - 1, n, n + 1) if 0 < x < 16)


def posterior(k, z):
    """Mass of Z=z and posterior probability that R=1."""
    a = (16 - k) * (6 if z else 10)
    b = k * (10 if z else 6)
    return Q(a + b, 256), Q(b, a + b)


def joint(q, errors):
    """Rows are inspection replies. Columns refer to R=0 and R=1."""
    q = Q(q)
    e0, e1 = errors
    return (
        ((1 - q) * (16 - e0) / 16, q * e1 / 16),
        ((1 - q) * e0 / 16, q * (16 - e1) / 16),
    )


def value(table, rule):
    if len(rule) == 1:
        return table[0][int(rule)] + table[1][int(rule)]
    return table[0][int(rule[0])] + table[1][int(rule[1])] - PRICE


def choose(q, errors):
    """Optimize separately within each action before comparing actions."""
    table = joint(q, errors)
    stop = str(int(q > Q(1, 2)))
    read = "".join(str(int(b > a)) for a, b in table)
    best = read if value(table, read) > value(table, stop) else stop
    if best != max(RULES, key=lambda rule: value(table, rule)):
        raise ArithmeticError("Tie or rule mismatch")
    return best


def guarded(q, estimated, rule, grid=False):
    """Keep the fitted reply map fixed over all plausible true tables.

    Primary uncertainty is +/-1 count per row with endpoints excluded.
    As a sensitivity check, grid=True additionally grants knowledge that
    both row counts equal one of the four registered channel counts.
    Neither version sees the actual rate. Strict gain must hold throughout.
    """
    stop = str(int(q > Q(1, 2)))
    if len(rule) == 1:
        return stop
    seen = False
    for x, y in product(*map(neighbors, estimated)):
        if grid and not (x == y and x in RATES):
            continue
        seen = True
        if value(joint(q, (x, y)), rule) <= max(q, 1 - q):
            return stop
    if not seen:
        raise ValueError("No feasible law")
    return rule


def decisions(q, truth, estimated):
    stop = str(int(q > Q(1, 2)))
    fitted = choose(q, estimated)
    # Estimated P(S=1|R=1) - P(S=1|R=0) lies strictly between -1/2 and 0.
    weak_negative = 16 < sum(estimated) < 24
    return {
        "passive": stop,
        "oracle": choose(q, truth),
        "estimated": fitted,
        "ignoreWeakNegative": stop if weak_negative else fitted,
        "robust": guarded(q, estimated, fitted),
        "robustGrid": guarded(q, estimated, fitted, grid=True),
    }


def direct(k, d, policy):
    """Independent count over R, passive reading, inspection reading."""
    hits = calls = mass = 0
    for r, z, s in product((0, 1), repeat=3):
        weight = (
            (k if r else 16 - k) * (10 if r == z else 6) * (16 - d if r == s else d)
        )
        rule = policy[z]
        ask = len(rule) == 2
        pred = int(rule[s if ask else 0])
        hits += weight * (r == pred)
        calls += weight * ask
        mass += weight
    if mass != 4096:
        raise ArithmeticError("Incorrect joint distribution")
    return Q(hits, mass), Q(calls, mass)


def evaluate(k, d, err0, err1):
    truth = (d, d)
    estimate = (d + err0, d + err1)
    if (
        k not in PRIORS
        or d not in RATES
        or any(x not in neighbors(d) for x in estimate)
    ):
        raise ValueError("Outside registered grid")
    scores = {key: {m: Q(0) for m in MEASURES} for key in METHODS}
    plans = {key: [] for key in METHODS}
    for z in (0, 1):
        mass, q = posterior(k, z)
        table = joint(q, truth)
        rules = decisions(q, truth, estimate)
        oracle = value(table, rules["oracle"])
        fixed_action = {
            size: max(value(table, r) for r in RULES if len(r) == size)
            for size in (1, 2)
        }
        for key, rule in rules.items():
            plans[key].append(rule)
            paid = int(len(rule) == 2)
            achieved = value(table, rule)
            # Give the selected action an oracle decoder as the intermediate
            # step, including constant decoders if the test was unnecessary.
            intermediate = fixed_action[len(rule)]
            selection = oracle - intermediate
            interpretation = intermediate - achieved
            regret = oracle - achieved
            if (
                min(regret, selection, interpretation) < 0
                or regret != selection + interpretation
            ):
                raise ArithmeticError("Invalid conditional decomposition")
            fields = (
                paid,
                achieved + paid * PRICE,
                achieved,
                regret,
                selection,
                interpretation,
            )
            for metric, x in zip(MEASURES, fields, strict=True):
                scores[key][metric] += mass * x
    for key, score in scores.items():
        hits, calls = direct(k, d, plans[key])
        if (
            hits != score["hits"]
            or calls != score["calls"]
            or hits - PRICE * calls != score["utility"]
            or scores["oracle"]["utility"] - score["utility"] != score["regret"]
            or score["selection"] + score["interpretation"] != score["regret"]
        ):
            raise ArithmeticError("Ex ante mismatch")
    for name in ("robust", "robustGrid"):
        if scores[name]["utility"] < scores["passive"]["utility"]:
            raise ArithmeticError("Certified gain failed")
    return {
        "prior16": k,
        "disagreement16": d,
        "errors": [err0, err1],
        "estimated16": list(estimate),
        "policies": plans,
        "scores": scores,
    }


def counterexample(row, key):
    return {
        **{k: row[k] for k in ("prior16", "disagreement16", "errors", "estimated16")},
        "oracle": row["policies"]["oracle"],
        "chosen": row["policies"][key],
        "oracleUtility": row["scores"]["oracle"]["utility"],
        "passiveUtility": row["scores"]["passive"]["utility"],
        **row["scores"][key],
    }


def stats(rows, key):
    scores = [r["scores"][key] for r in rows]
    diff = [
        s["utility"] - r["scores"]["passive"]["utility"]
        for r, s in zip(rows, scores, strict=True)
    ]
    reference = [r["scores"]["estimated"]["utility"] for r in rows]
    return {
        **{m + "Mean": sum(s[m] for s in scores) / len(rows) for m in MEASURES},
        **{
            m + "Cases": sum(s[m] > 0 for s in scores)
            for m in ("regret", "selection", "interpretation")
        },
        "bothLosses": sum(
            s["selection"] > 0 and s["interpretation"] > 0 for s in scores
        ),
        "abovePassive": sum(x > 0 for x in diff),
        "belowPassive": sum(x < 0 for x in diff),
        "aboveEstimated": sum(
            s["utility"] > v for s, v in zip(scores, reference, strict=True)
        ),
        "belowEstimated": sum(
            s["utility"] < v for s, v in zip(scores, reference, strict=True)
        ),
        "maxRegret": max(s["regret"] for s in scores),
    }


def study():
    rows = [
        evaluate(k, d, x - d, y - d)
        for k, d in product(PRIORS, RATES)
        for x, y in product(neighbors(d), repeat=2)
    ]
    if len(rows) != 104:
        raise ArithmeticError("Incomplete grid")
    worst = {
        key: counterexample(max(rows, key=lambda r: r["scores"][key]["regret"]), key)
        for key in METHODS
        if key != "oracle"
    }
    return {
        "summary": {
            "points": len(rows),
            "passiveBranches": 2 * len(rows),
            "decompositions": 2 * len(rows) * len(METHODS),
            "directChecks": len(rows) * len(METHODS),
            **{key: stats(rows, key) for key in METHODS},
        },
        "byDisagreement": {
            str(d): {
                key: stats([r for r in rows if r["disagreement16"] == d], key)
                for key in METHODS
            }
            for d in RATES
        },
        "worst": worst,
        "rows": rows,
        "notes": [
            "Each row is one legal count error pair. Overall means weight the 104 rows equally. Channel means weight rows within one channel equally.",
            "Predictions for passive reports 0 and 1 are shown in that order. One digit stops. Two digits give the predictions for inspection replies 0 and 1.",
            "All utilities subtract 1/64 per inspection. Selection loss holds the action fixed with an oracle decoder. Interpretation loss is the remaining regret.",
            "robust tests all independent count errors in {-1,0,1} around the estimate excluding endpoints. robustGrid also knows the symmetric four-rate support.",
            "Worst regret ties use the first row in prior, disagreement and error order.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
