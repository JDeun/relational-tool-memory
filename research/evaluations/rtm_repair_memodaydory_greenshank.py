"""GREENSHANK. Exact value of revisiting a noisy source edit.

The two observations are independent conditional on the true source.
The experiment assumes their error laws and the prior are known exactly.
"""

import json
from fractions import Fraction
from itertools import combinations, product
from math import lcm

ARMS = ("ignore", "strict", "bayes", "always", "selective")
ERRORS = (1, 4, 6, 8, 10, 12, 15)
SCALE = 8 * 16 * 16 * 4
# For equal weighting across settings after conditioning on a B report.
COMMON = lcm(*((8 - d) * e + d * (16 - e) for d in range(1, 8) for e in ERRORS))
METRICS = ("changes", "fixed", "lost", "gain", "net")


def decide(wa, wb, a, b):
    """Source masses can be unnormalized. Rates a and b are in quarters."""
    return int(wa * a + wb * b > 2 * (wa + wb))


def effects(pred, prior, positive, likelihood, cost):
    """Paired outcomes at fixed source and edit. Each count is out of 64."""
    changed = sum(p for bit, p in zip(pred, likelihood, strict=True) if bit != prior)
    fixed = changed * (positive if prior == 0 else 4 - positive)
    lost = 4 * changed - fixed
    return {
        "changes": 4 * changed,
        "fixed": fixed,
        "lost": lost,
        "gain": fixed - lost,
        "net": fixed - lost - cost,
    }


def evaluate(d, e, h, a, b, cost):
    """d/8, e/16, h/16, a/4, b/4 and cost/64, all passed as integers."""
    prior = decide(8 - d, d, a, b)
    positive = (a, b)
    likelihood = ((16 - h, h), (h, 16 - h))
    arms = {k: {"hits": 0, "value": 0, "changes": 0, "checks": 0} for k in ARMS}
    checks = []
    for edit in (0, 1):
        wa = (8 - d) * (e if edit else 16 - e)
        wb = d * (16 - e if edit else e)
        mass = wa + wb
        bayes = decide(wa, wb, a, b)
        updated = tuple(
            decide(wa * likelihood[0][z], wb * likelihood[1][z], a, b) for z in (0, 1)
        )

        # Scores below are joint masses of a correct answer and this edit.
        def hits(pred, wa=wa, wb=wb):
            return sum(
                w
                * sum(
                    p * (rate if bit else 4 - rate)
                    for p, bit in zip(probs, pred, strict=True)
                )
                for w, rate, probs in zip((wa, wb), positive, likelihood, strict=True)
            )

        buy = hits(updated) - hits((bayes, bayes)) > cost * mass
        checks.append(buy)
        strict = int(positive[edit] > 2)
        decisions = {
            "ignore": (prior, prior),
            "strict": (strict, strict),
            "bayes": (bayes, bayes),
            "always": updated,
            "selective": updated if buy else (bayes, bayes),
        }
        for k, pred in decisions.items():
            charge = cost if k == "always" or (k == "selective" and buy) else 0
            stat = arms[k]
            correct = hits(pred)
            stat["hits"] += correct
            stat["value"] += correct - charge * mass
            stat["checks"] += mass if charge else 0
            changed = 0
            if edit:
                stat["reportB"] = {}
            for s, w in enumerate((wa, wb)):
                effect = effects(pred, prior, positive[s], likelihood[s], charge)
                changed += w * effect["changes"]
                if edit:
                    stat["reportB"]["actual" if s else "mistaken"] = effect
            stat["changes"] += changed
    return {
        "input": {"d": d, "e": e, "h": h, "a": a, "b": b, "cost": cost},
        "massB": {"mistaken": (8 - d) * e, "actual": d * (16 - e)},
        "checkAfterA": checks[0],
        "checkAfterB": checks[1],
        "arms": arms,
    }


def sign(x):
    return "positive" if x > 0 else "negative" if x < 0 else "zero"


def sums():
    return dict.fromkeys(METRICS, 0)


def by_arm():
    return {
        "mistaken": sums(),
        "actual": sums(),
        "equal": sums(),
        "frequency": sums(),
        "pooled": sums(),
        **{m: {"differentSign": 0, "oppositeSign": 0} for m in ("gain", "net")},
    }


def record_b(total, examples, row, k):
    """Equal case weights versus source frequencies at fixed edit B."""
    pair = row["arms"][k]["reportB"]
    mass = row["massB"]
    m = sum(mass.values())
    for metric in METRICS:
        x = pair["mistaken"][metric]
        y = pair["actual"][metric]
        equal = x + y
        weighted = x * mass["mistaken"] + y * mass["actual"]
        total["mistaken"][metric] += x
        total["actual"][metric] += y
        total["equal"][metric] += equal
        total["frequency"][metric] += weighted * (COMMON // m)
        total["pooled"][metric] += weighted
        if metric in ("gain", "net"):
            total[metric]["differentSign"] += sign(weighted) != sign(equal)
            total[metric]["oppositeSign"] += weighted * equal < 0
            if weighted * equal < 0:
                key = k + "_" + metric
                if key not in examples:
                    examples[key] = {
                        "input": row["input"],
                        "massB": mass,
                        "reportB": pair,
                        "frequency": str(Fraction(weighted, m * 64)),
                        "equal": str(Fraction(equal, 128)),
                    }


def study():
    totals = {k: dict.fromkeys(("hits", "value", "changes", "checks"), 0) for k in ARMS}
    edits = {k: by_arm() for k in ARMS}
    comparisons = {
        (k, j): dict.fromkeys(
            ("better", "tie", "worse", "delta", "maxGain", "maxLoss"), 0
        )
        for j, k in combinations(ARMS, 2)
    }
    plans = dict.fromkeys(("never", "onlyA", "onlyB", "both"), 0)
    examples = {}
    n = mass_b = better_both = 0
    for args in product(range(1, 8), ERRORS, ERRORS, range(5), range(5), (1, 8)):
        row = evaluate(*args)
        n += 1
        mass_b += sum(row["massB"].values())
        arms = row["arms"]
        plan = ("never", "onlyA", "onlyB", "both")[
            row["checkAfterA"] + 2 * row["checkAfterB"]
        ]
        plans[plan] += 1
        if plan in ("onlyA", "onlyB") and plan not in examples:
            examples[plan] = row
        selective = arms["selective"]["value"]
        fixed = max(arms["bayes"]["value"], arms["always"]["value"])
        if selective < fixed:
            raise ArithmeticError("conditional value below fixed choice")
        better_both += selective > fixed
        for k in ARMS:
            for metric in totals[k]:
                totals[k][metric] += arms[k][metric]
            record_b(edits[k], examples, row, k)
        for (k, j), counts in comparisons.items():
            delta = arms[k]["value"] - arms[j]["value"]
            counts["better" if delta > 0 else "worse" if delta < 0 else "tie"] += 1
            counts["delta"] += delta
            if delta > counts["maxGain"]:
                counts["maxGain"] = delta
                if k == "selective" and j in ("always", "bayes"):
                    examples["maxGainOver_" + j] = row
            counts["maxLoss"] = max(counts["maxLoss"], -delta)
    for k in ARMS:
        for metric, v in totals[k].items():
            totals[k][metric] = str(
                Fraction(v, n * (128 if metric == "checks" else SCALE))
            )
        for group, denom in (
            ("mistaken", n),
            ("actual", n),
            ("equal", 2 * n),
            ("frequency", COMMON * n),
            ("pooled", mass_b),
        ):
            for metric, v in edits[k][group].items():
                edits[k][group][metric] = str(Fraction(v, 64 * denom))
    for counts in comparisons.values():
        for metric in ("delta", "maxGain", "maxLoss"):
            counts[metric] = str(
                Fraction(counts[metric], SCALE * (n if metric == "delta" else 1))
            )
    return {
        "summary": {
            "conditions": n,
            "plans": plans,
            "betterThanBoth": better_both,
            "arms": totals,
            "utility": {k + "_vs_" + j: v for (k, j), v in comparisons.items()},
            "reportB": edits,
        },
        "examples": examples,
        "units": {
            "d": 8,
            "e": 16,
            "h": 16,
            "a": 4,
            "b": 4,
            "cost": 64,
            "exampleMassBAndChecks": 128,
            "exampleHitsValueChanges": SCALE,
            "exampleReportB": 64,
        },
        "note": (
            "Known rates and conditionally independent observations. Summary averages weight settings equally. "
            "Changes, fixes and losses compare to ignoring the edit on the same outcome. Gain is fixed minus lost, net subtracts recheck cost. "
            "For B reports, equal gives each true source half, frequency conditions on the report within each setting, pooled weights settings by report frequency. "
            "DifferentSign includes ties, oppositeSign excludes them. Utility compares the first policy to the second."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
