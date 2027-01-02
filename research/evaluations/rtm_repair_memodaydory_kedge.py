"""KEDGE. Exact population objectives on two equally likely contexts.

Columns are (++,+-,-+,--). A rule emits one ordered sign pair per context.
Conditioning on flip/hold uses its total mass over both contexts.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product

SIGNS = (1, -1)
OUTCOMES = tuple(product(SIGNS, repeat=2))
FEATURES = ((1, 0), (1, 1))
METRICS = ("individual", "joint", "flip", "hold", "balanced")
ALPHA = Q(1, 10)


def distributions():
    for i, j, k in combinations(range(1, 8), 3):
        yield i, j - i, k - j, 8 - k


def masses(rows):
    return {
        "flip": sum(y + z for _, y, z, _ in rows),
        "hold": sum(x + w for x, _, _, w in rows),
    }


def score(rows, rule):
    """Independent label-by-label hit count, without choosing ties."""
    total = hits = 0
    size = Counter()
    both = Counter()
    for row, (u, v) in zip(rows, rule, strict=True):
        for count, (a, b) in zip(row, OUTCOMES, strict=True):
            kind = "hold" if a == b else "flip"
            size[kind] += count
            total += count
            hits += count * ((a == u) + (b == v))
            both[kind] += count * ((a, b) == (u, v))
    flip = Q(both["flip"], size["flip"])
    hold = Q(both["hold"], size["hold"])
    return {
        "individual": Q(hits, 2 * total),
        "joint": Q(both.total(), total),
        "flip": flip,
        "hold": hold,
        "balanced": (flip + hold) / 2,
    }


def _best(mapping):
    maximum = max(mapping.values())
    return {k for k, v in mapping.items() if v == maximum}


def _local(row, totals, metric):
    # The marginal signs maximize individual correctness, while exact pair
    # hits compare joint masses. Common and difference are unnormalized sums.
    pp, pn, np, nn = row
    common, difference = pp - nn, pn - np
    values = {}
    for (a, b), count in zip(OUTCOMES, row, strict=True):
        kind = "hold" if a == b else "flip"
        if metric == "individual":
            value = (a + b) * common + (a - b) * difference
        elif metric == "joint":
            value = count
        elif metric == "balanced":
            value = Q(count, totals[kind])
        else:
            value = count if metric == kind else 0
        values[a, b] = value
    return _best(values)


def optima(rows, scores):
    totals = masses(rows)
    winners = {}
    for name in METRICS:
        best = _best({rule: s[name] for rule, s in scores.items()})
        local = [_local(row, totals, name) for row in rows]
        if best != set(product(*local)):
            raise ArithmeticError(("Disagreement on maximizing rules", rows, name))
        winners[name] = best
    return winners


def comparisons(scores, winners):
    base = winners["individual"]

    def improves(rule, reference):
        return all(scores[rule][k] > scores[reference][k] for k in ("flip", "hold"))

    better = {ref: {r for r in scores if improves(r, ref)} for ref in base}
    return {
        "someIndividualOptimum": any(better.values()),
        "eachIndividualOptimum": all(better.values()),
        "oneRuleBeatsAllIndividualOptima": bool(set.intersection(*better.values())),
        "withinIndividualOptima": any(options & base for options in better.values()),
    }


def _solve(g00, g01, g11, y0, y1):
    det = g00 * g11 - g01 * g01
    if det <= 0:
        raise ArithmeticError("Expected positive definite ridge system")
    return ((g11 * y0 - g01 * y1) / det, (g00 * y1 - g01 * y0) / det)


def ridge(rows):
    """Penalize both coordinates. Each stratum contributes weight eight."""
    totals = masses(rows)
    gram00 = gram11 = ALPHA
    gram01 = Q(0)
    rhs = [[Q(0), Q(0)] for _ in range(4)]
    weight = Counter()
    for row, (u, v) in zip(rows, FEATURES, strict=True):
        for count, (a, b) in zip(row, OUTCOMES, strict=True):
            kind = "hold" if a == b else "flip"
            w = Q(8 * count, totals[kind])
            weight[kind] += w
            gram00 += w * u * u
            gram01 += w * u * v
            gram11 += w * v * v
            for target, q in zip((a, b, Q(a + b, 2), Q(a - b, 2)), rhs, strict=True):
                q[0] += w * u * target
                q[1] += w * v * target
    if weight != {"flip": 8, "hold": 8}:
        raise ArithmeticError("Strata not balanced")
    direct_a, direct_b, common, difference = (
        _solve(gram00, gram01, gram11, *q) for q in rhs
    )
    for sign, direct in zip(SIGNS, (direct_a, direct_b), strict=True):
        if direct != tuple(
            c + sign * d for c, d in zip(common, difference, strict=True)
        ):
            raise ArithmeticError("Ridge weights failed to reconstruct")
    scores = []
    for u, v in FEATURES:
        a, b, c, d = (
            u * x + v * y for x, y in (direct_a, direct_b, common, difference)
        )
        if (a, b) != (c + d, c - d):
            raise ArithmeticError("Ridge outputs failed to reconstruct")
        scores.append((a, b))
    return tuple(scores)


def report():
    contexts = tuple(distributions())
    if len(set(contexts)) != 35 or len(contexts) != 35:
        raise ArithmeticError("Wrong positive composition count")
    rules = tuple(product(OUTCOMES, repeat=2))
    ties = {name: Counter() for name in METRICS}
    conflict = Counter()
    improvements = Counter()
    no_common = ridge_matches = checked = 0
    max_means = Counter()
    for rows in product(contexts, repeat=2):
        scores = {rule: score(rows, rule) for rule in rules}
        winners = optima(rows, scores)
        for name, winning in winners.items():
            ties[name][len(winning)] += 1
            max_means[name] += max(s[name] for s in scores.values())
        for a, b in combinations(METRICS, 2):
            conflict[a + "_" + b] += not (winners[a] & winners[b])
        no_common += not set.intersection(*winners.values())
        improvements.update(comparisons(scores, winners))
        signed = ridge(rows)
        # The ridge diagnostic uses a strict positive threshold only.
        # Ties in the population optima above are never resolved this way.
        predicted = tuple(tuple(1 if z > 0 else -1 for z in pair) for pair in signed)
        ridge_matches += predicted in winners["balanced"]
        checked += 1
    return {
        "contextsPerDistribution": 2,
        "compositions": len(contexts),
        "distributions": checked,
        "rulesPerDistribution": len(rules),
        "ruleEvaluations": checked * len(rules),
        "analyticOptimumSetsMatched": checked * len(METRICS),
        "meanMaximum": {name: str(max_means[name] / checked) for name in METRICS},
        "optimalRuleCountHistogram": {
            k: {str(i): n for i, n in v.items()} for k, v in ties.items()
        },
        "noCommonOptimum": dict(conflict),
        "noCommonAcrossAll": no_common,
        "strictFlipAndHoldGains": dict(improvements),
        "ridge": {
            "alpha": str(ALPHA),
            "weightPerStratum": 8,
            "coefficientEqualities": checked * 4,
            "scoreEqualities": checked * 4,
            "balancedOptimalAtStrictPositiveThreshold": ridge_matches,
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
