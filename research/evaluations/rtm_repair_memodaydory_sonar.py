"""SONAR. Exact comparison of joint and independent posteriors for mode 0."""

import json
from fractions import Fraction
from math import comb

DEN = 12
UNIT = DEN**3  # q has denominator DEN and the product posterior has DEN**2.


def distributions():
    """All four-cell mass vectors in lexicographic order, with cells 00,01,10,11."""
    for a in range(DEN + 1):
        for b in range(DEN - a + 1):
            for c in range(DEN - a - b + 1):
                yield a, b, c, DEN - a - b - c


def positive(q, weights):
    """Unnormalized mode-0 positives, with weights indexed by (G,R)."""
    a, b, c, d = q
    p00, p01, p10, p11 = weights
    # At G=1 the first bit flips. Then 00 and 11 always give 1, and 01 gives R.
    return (p00 + p01) * (b + c) + p01 * d + (p10 + p11) * (a + d) + p11 * b


def compare(q, pi):
    """Return both forecasts scaled by UNIT, checking the signed identity."""
    g, r = pi[2] + pi[3], pi[1] + pi[3]
    independent = ((DEN - g) * (DEN - r), (DEN - g) * r, g * (DEN - r), g * r)
    joint = DEN * positive(q, pi)
    product = positive(q, independent)
    covariance = DEN * pi[3] - g * r  # scaled by DEN**2
    if joint - product != (q[1] - q[3]) * covariance:
        raise ArithmeticError((q, pi, joint, product, covariance))
    return joint, product


def example(q, pi):
    joint, product = compare(q, pi)
    return {
        "q": q,
        "pi": pi,
        "g": pi[2] + pi[3],
        "r": pi[1] + pi[3],
        "jointPositive": str(Fraction(joint, UNIT)),
        "productPositive": str(Fraction(product, UNIT)),
        "jointAction": int(2 * joint > UNIT),
        "productAction": int(2 * product > UNIT),
    }


def summarize(inputs, states):
    """Give each pair one vote. Both policies are scored under the joint law."""
    count = positive_delta = negative_delta = changes = strict = 0
    joint_tie_changes = product_tie_changes = split_groups = 0
    best_gain = 0
    max_delta = max_positive = max_negative = 0
    hit = product_hit = brier = product_brier = 0
    witnesses = {}
    for q in inputs:
        by_marginals = {}
        for pi in states:
            joint, product = compare(q, pi)
            count += 1
            delta = joint - product
            positive_delta += delta > 0
            negative_delta += delta < 0
            if abs(delta) > max_delta:
                max_delta = abs(delta)
                max_positive = max_negative = 0
                witnesses["maxAbsoluteDifference"] = example(q, pi)
            if abs(delta) == max_delta:
                max_positive += delta > 0
                max_negative += delta < 0

            action, other = 2 * joint > UNIT, 2 * product > UNIT
            optimal = joint if action else UNIT - joint
            baseline = joint if other else UNIT - joint
            hit += optimal
            product_hit += baseline
            # E[(Y-f)^2] = p - 2pf + f^2 for Y ~ Bernoulli(p).
            brier += joint * (UNIT - joint)
            product_brier += joint * (UNIT - 2 * product) + product**2
            if optimal - baseline > best_gain:
                best_gain = optimal - baseline
                witnesses["maxHitGain"] = example(q, pi)
            if action != other:
                changes += 1
                if 2 * joint == UNIT:
                    joint_tie_changes += 1
                elif 2 * product == UNIT:
                    product_tie_changes += 1
                else:
                    strict += 1
                    key = "strictJointOne" if action else "strictJointZero"
                    if key not in witnesses:
                        witnesses[key] = example(q, pi)

            # Within a fixed q, retain one strict witness per answer for each (g,r).
            if 2 * joint != UNIT:
                key = pi[2] + pi[3], pi[1] + pi[3]
                by_marginals.setdefault(key, {}).setdefault(action, pi)
        for answers in by_marginals.values():
            if len(answers) == 2:
                split_groups += 1
                if "sameMarginals" not in witnesses:
                    witnesses["sameMarginals"] = [
                        example(q, answers[False]),
                        example(q, answers[True]),
                    ]

    def totals(numerator, scale):
        return {
            "sum": str(Fraction(numerator, scale)),
            "mean": str(Fraction(numerator, scale * count)),
        }

    return {
        "pairs": count,
        "identityChecks": count,
        "jointMinusProduct": {
            "positive": positive_delta,
            "negative": negative_delta,
            "zero": count - positive_delta - negative_delta,
            "nonzero": positive_delta + negative_delta,
            "maxAbsolute": str(Fraction(max_delta, UNIT)),
            "positiveAtMaxAbsolute": max_positive,
            "negativeAtMaxAbsolute": max_negative,
        },
        "changed": {
            "total": changes,
            "bothStrict": strict,
            "jointTie": joint_tie_changes,
            "productTie": product_tie_changes,
        },
        "strictSplitGroupsByQGRMarginals": split_groups,
        "jointHit": totals(hit, UNIT),
        "productHit": totals(product_hit, UNIT),
        "hitGain": totals(hit - product_hit, UNIT),
        "maxHitGain": str(Fraction(best_gain, UNIT)),
        "jointBrier": totals(brier, UNIT**2),
        "productBrier": totals(product_brier, UNIT**2),
        "brierReduction": totals(product_brier - brier, UNIT**2),
        "examples": witnesses,
    }


def run():
    grid = tuple(distributions())
    if len(grid) != comb(DEN + 3, 3) or len(set(grid)) != len(grid):
        raise ArithmeticError("Incomplete grid")
    return {
        "experiment": "SONAR",
        "denominator": DEN,
        "cellOrder": ["00", "01", "10", "11"],
        "distributionsPerAxis": len(grid),
        "weighting": "uniform Cartesian grid",
        **summarize(grid, grid),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
