"""CUTLASSFISH. Exact states of a binary evidence ledger.

Let f_j(h) be the five predicates and d_j the positive minus negative counts.
The number of matches for h is sum_j n_{j,0} + sum_j d_j f_j(h). Thus the
first term cancels at normalization. Conversely, equality of posteriors makes
the two dot products differ by a constant since all priors are positive.
The five vectors 2 f_j - 1 are distinct nonconstant Walsh characters up to
sign. Each has sum zero and their Gram matrix is 8 I. Taking dot products
therefore recovers every d_j from the exponents, even modulo a common shift.

Reachability at length n is exactly |d|_1 <= n with the same parity. Start
with the unmatched responses, then distribute the remaining opposite pairs
among five commands. These are all multisets realizing d, without order or IDs.
"""

import json
from collections import Counter
from functools import cache
from itertools import combinations_with_replacement, product
from math import comb, gcd

FEATURES = tuple((s, a, b, s ^ a, s ^ b) for s, a, b in product((0, 1), repeat=3))
PRIOR = (5, 1, 1, 1, 1, 1, 1, 5)
EVENTS = tuple(product(range(5), (0, 1)))
COLUMNS = tuple(zip(*FEATURES, strict=True))
SIGNS = tuple(tuple(2 * v - 1 for v in col) for col in COLUMNS)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def gram(columns):
    return tuple(tuple(dot(a, b) for b in columns) for a in columns)


def replay(log):
    """Multiply integer likelihoods in event order. Denominators cancel."""
    masses = list(PRIOR)
    for command, answer in log:
        for i, h in enumerate(FEATURES):
            if h[command] == answer:
                masses[i] *= 3
    scale = gcd(*masses)
    return tuple(v // scale for v in masses)


def differences(log):
    d = [0] * 5
    for command, answer in log:
        d[command] += 2 * answer - 1
    return tuple(d)


def coefficients(exponents):
    values = tuple(dot(col, exponents) for col in SIGNS)
    if any(x % 4 for x in values):
        raise ValueError("nonintegral signed count")
    return tuple(x // 4 for x in values)


@cache
def state(d):
    scores = tuple(dot(d, h) for h in FEATURES)
    low = min(scores)
    shifted = tuple(t - low for t in scores)
    if coefficients(shifted) != d:
        raise ArithmeticError("count recovery")
    raw = tuple(p * 3**k for p, k in zip(PRIOR, shifted, strict=True))
    scale = gcd(*raw)
    return tuple(v // scale for v in raw)


@cache
def answers(weights):
    total = sum(weights)
    return tuple(int(2 * dot(weights, col) > total) for col in COLUMNS)


def append(d, event):
    command, answer = event
    updated = list(d)
    updated[command] += 2 * answer - 1
    return tuple(updated)


@cache
def table(d):
    base = state(d)
    results = [answers(base)]
    for event in EVENTS:
        command, answer = event
        updated = tuple(
            p * (3 if h[command] == answer else 1)
            for h, p in zip(FEATURES, base, strict=True)
        )
        truth = state(append(d, event))
        if any(
            a * sum(truth) != b * sum(updated)
            for a, b in zip(updated, truth, strict=True)
        ):
            raise ArithmeticError("next posterior")
        result = answers(truth)
        check = tuple(
            int(
                sum(p if h[j] else -p for h, p in zip(FEATURES, updated, strict=True))
                > 0
            )
            for j in range(5)
        )
        if check != result:
            raise ArithmeticError("next decisions")
        results.append(result)
    return tuple(results)


def reachable(n):
    """Count lattice shells separately, including the all-zero shell."""
    return int(n % 2 == 0) + sum(
        comb(5, k) * 2**k * comb(radius - 1, k - 1)
        for radius in range(n, 0, -2)
        for k in range(1, min(5, radius) + 1)
    )


def multiplicity(n, d):
    extra = n - sum(map(abs, d))
    if extra < 0 or extra % 2:
        return 0
    return comb(extra // 2 + 4, 4)


def witness(left, right):
    """Both histories have the same length and current five answers."""

    def predict(log):
        mass = replay(log)
        total = sum(mass)
        return tuple(int(2 * dot(mass, c) > total) for c in COLUMNS)

    now = predict(left)
    if predict(right) != now:
        raise ValueError("current decisions differ")
    for event in EVENTS:
        after = [predict(log + (event,)) for log in (left, right)]
        if after[0] != after[1]:
            return {
                "histories": [left, right],
                "current": now,
                "additional": event,
                "after": after,
            }
    raise ArithmeticError("no separating observation")


def length(n):
    count = Counter()
    representative = {}
    for history in combinations_with_replacement(EVENTS, n):
        d = differences(history)
        if replay(history) != state(d):
            raise ArithmeticError("posterior mismatch")
        count[d] += 1
        representative.setdefault(d, history)
    if sum(count.values()) != comb(n + 9, 9) or len(count) != reachable(n):
        raise ArithmeticError("enumeration versus lattice count")
    if any(v != multiplicity(n, d) for d, v in count.items()):
        raise ArithmeticError("multiset multiplicity")
    posteriors = {state(d) for d in count}
    if len(posteriors) != len(count):
        raise ArithmeticError("distinct differences collided")
    tables = set()
    by_current = {}
    example = None
    for d in count:
        profile = table(d)
        tables.add(profile)
        other = by_current.setdefault(profile[0], d)
        if example is None and table(other) != profile:
            example = witness(representative[other], representative[d])
    if (example is None) != (len(by_current) == len(tables)):
        raise ArithmeticError("witness classification")
    classes = {
        "differences": len(count),
        "posterior": len(posteriors),
        "current": len(by_current),
        "current_and_next": len(tables),
    }
    return {
        "n": n,
        "histories": sum(count.values()),
        "states": classes,
        "fixed_width_bits": {k: (v - 1).bit_length() for k, v in classes.items()},
        "lattice_count": reachable(n),
        "witness": example,
    }


def study():
    matrix = gram(SIGNS)
    if any(map(sum, SIGNS)) or matrix != tuple(
        tuple(8 * int(i == j) for j in range(5)) for i in range(5)
    ):
        raise ArithmeticError("orthogonality")
    rows = [length(n) for n in range(9)]
    if not any(r["witness"] for r in rows):
        raise ArithmeticError("missing counterexample")
    return {
        "rows": rows,
        "histories": sum(r["histories"] for r in rows),
        "signed_gram": matrix,
        "event_order": EVENTS,
        "proof": __doc__,
        "scope": "Fixed length is public. Tables include today's five answers and the five answers after each of ten possible next observations, even at n=8. Minimum bits describe static class labels, not a streaming implementation, event identities, or deletion storage. Ties give zero.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
