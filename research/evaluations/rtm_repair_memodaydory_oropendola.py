"""OROPENDOLA. Allocate paired requests and known-source report checks."""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import comb

SIGNS = (1, -1)
RATES = (1, 2, 3)  # q in quarters
BINS = tuple(product(SIGNS, repeat=2))
PRIOR_TOTAL = 4**3 * len(RATES)


def weight(sign):
    """Numerator over four, for a hidden sign prior or a noise multiplier."""
    return 3 if sign == 1 else 1


def request(e, r, rate):
    """Masses out of 64 for (command, report) from the same hidden execution."""
    return tuple(
        rate * weight(b * e) * weight(y * r)
        + (4 - rate) * weight(-b * e) * weight(-y * r)
        for b, y in BINS
    )


def uncalibrated():
    """Even with unlimited paired requests only the class is observable."""
    classes = defaultdict(lambda: defaultdict(int))
    for c, e, r, rate in product(SIGNS, SIGNS, SIGNS, RATES):
        probs = request(e, r, rate)
        assert sum(probs) == 64
        assert (c * e, probs) == ((-c) * (-e), request(-e, -r, 4 - rate))
        classes[c * e, probs][c, e] += weight(c) * weight(e) * weight(r)
    assert sum(sum(v.values()) for v in classes.values()) == PRIOR_TOTAL
    assert all(len(v) == 2 for v in classes.values())
    return {
        "classes": len(classes),
        "ceiling": Fraction(
            sum(max(v.values()) for v in classes.values()), PRIOR_TOTAL
        ),
        "complement_verified": True,
    }


def histograms(n):
    """All four-cell histograms and their multinomial multiplicities."""
    for a in range(n + 1):
        for b in range(n - a + 1):
            left = n - a - b
            pairs = comb(n, a) * comb(n - a, b)
            for c in range(left + 1):
                yield (a, b, c, left - c), pairs * comb(left, c)


def accuracy(n, m):
    """Exact MAP identification with n requests and m independent standards."""
    standards = [(comb(m, j), 3**j, 3 ** (m - j)) for j in range(m + 1)]
    laws = {(e, r): [request(e, r, rate) for rate in RATES] for e, r in BINS}
    hits = total = 0
    for (a, b, c, d), multiplicity in histograms(n):
        # A single unknown q applies to the full sequence. Sum only after
        # multiplying all request likelihoods. R is shared with the standards.
        likelihood = {
            key: weight(key[1])
            * sum(u**a * v**b * w**c * x**d for u, v, w, x in vectors)
            for key, vectors in laws.items()
        }
        for ways, plus, minus in standards:
            pos = likelihood[1, 1] * plus + likelihood[1, -1] * minus
            neg = likelihood[-1, 1] * plus + likelihood[-1, -1] * minus
            # Given CE, guessing E also specifies C. Priors for E=+,- are
            # 9:1 if CE=+ and 3:3 if CE=- (unnormalized over both CE values).
            count = ways * multiplicity
            hits += count * (max(9 * pos, neg) + 3 * max(pos, neg))
            total += count * (12 * pos + 4 * neg)
    assert total == PRIOR_TOTAL * 64**n * 4**m
    return Fraction(hits, total)


def allocate(budget):
    scores = [accuracy(budget - checks, checks) for checks in range(budget + 1)]
    best = max(scores)
    return {
        "by_checks": scores,
        "best_checks": scores.index(best),
        "best": best,
        "half": scores[budget // 2],
        "none": scores[0],
    }


def study():
    limit = uncalibrated()
    budgets = {b: allocate(b) for b in (4, 8, 16)}
    assert all(x["none"] <= limit["ceiling"] for x in budgets.values())
    return {"uncalibrated": limit, "budgets": budgets}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
