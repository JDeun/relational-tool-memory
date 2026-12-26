"""GOOSENECK. Learn persistence from separate, unlabelled environment pairs.

Within a side, at least one disagreement rules out a copied error. Conditional
on a positive indicator its finer history has the independent-type law for all
q. The sides are exchangeable, so the number of positive sides suffices. Test
history has a fair initial type and does not itself update the training prior
on q. New-type predictive probabilities are affine in q, hence integrating
the posterior is exactly equivalent to substituting its mean before planning.
"""

import json
from collections import Counter
from fractions import Fraction as F
from functools import cache
from math import comb

import rtm_repair_memodaydory_scupper as s

P = F(1, 3)
Q = (F(1, 8), F(1, 2), F(7, 8))
HISTORY = 16
RULES = ("bayes", "mode", "ignore", "known")
FIELDS = (
    "orAccuracy",
    "xorAccuracy",
    "probe",
    "net",
    "answerDifference",
    "probeDifference",
)


def weights(m, q):
    """Integer probabilities of zero, one, two marked sides and their divisor."""
    if m < 1 or not 0 <= q <= 1:
        raise ValueError("Invalid persistence or side length")
    same = 5**m
    total = 9**m
    mark = total - same
    a, b = q.numerator, q.denominator
    both = a * mark * mark
    numerators = (2 * b * total * same + both, 2 * mark * (b * total - a * mark), both)
    divisor = 2 * b * total**2
    if min(numerators) < 0 or sum(numerators) != divisor:
        raise ArithmeticError("Invalid pair masses")
    return numerators, divisor


def posterior_indices(likelihoods):
    """Return the unreduced mean numerator, denominator and tied-mode index."""
    a, b, c = likelihoods
    largest = max(a, b, c)
    if largest <= 0 or min(a, b, c) < 0:
        raise ValueError("Invalid likelihoods")
    mode = 1 if b == largest else (0 if a == largest else 2)
    return a + 4 * b + 7 * c, 8 * (a + b + c), mode


@cache
def partition():
    # At p=1/3, observation 00 is the only actionable one. Over the
    # admissible interval of new copy probabilities [1/8,7/8], SCUPPER
    # probes strictly above 281/2000, flips its post-00-probe choice above
    # 2/11 and its unprobed choice above 1/4. Other cutoffs (1/10 and
    # 719/800) are outside. Keep every breakpoint separately for exact ties.
    points = set(Q)
    for rho, _ in s.histories(HISTORY, P):
        if 2 * rho == 1:
            continue
        for w in (F(281, 2000), F(2, 11), F(1, 4)):
            pivot = (w + rho - 1) / (2 * rho - 1)
            if Q[0] < pivot < Q[-1]:
                points.add(pivot)
    return tuple(sorted(points))


def representative(a, b, cuts):
    """Group mean values by identical decisions, without rounding a threshold."""
    lo, hi = 0, len(cuts)
    while lo < hi:
        mid = (lo + hi) // 2
        x = cuts[mid]
        diff = a * x.denominator - b * x.numerator
        if diff == 0:
            return x
        if diff < 0:
            hi = mid
        else:
            lo = mid + 1
    if not 0 < lo < len(cuts):
        raise ValueError("Posterior outside known support")
    return (cuts[lo - 1] + cuts[lo]) / 2


def allocations(m, n):
    """Exact distribution of fitted decision regions under each true q."""
    if n < 0:
        raise ValueError("Negative number of pairs")
    cuts = partition()
    powers = []
    # Use a common denominator 16*9**(2*m) in all three worlds.
    base = 16 * 9 ** (2 * m)
    for q in Q:
        masses, den = weights(m, q)
        if base % den:
            raise ArithmeticError("Incompatible denominator")
        powers.append(
            tuple(tuple((v * (base // den)) ** i for i in range(n + 1)) for v in masses)
        )
    tables = [{rule: Counter() for rule in RULES} for _ in Q]
    for j in range(n + 1):
        first = comb(n, j)
        for k in range(n - j + 1):
            i = n - j - k
            likelihoods = tuple(zero[i] * one[j] * two[k] for zero, one, two in powers)
            a, b, mode = posterior_indices(likelihoods)
            policy = representative(a, b, cuts)
            multiplicity = first * comb(n - j, k)
            for result, mass in zip(tables, likelihoods, strict=True):
                count = mass * multiplicity
                result["bayes"][policy] += count
                result["mode"][Q[mode]] += count
    denominator = base**n
    for q, result in zip(Q, tables, strict=True):
        result["ignore"][Q[1]] = denominator
        result["known"][q] = denominator
        if any(sum(row.values()) != denominator for row in result.values()):
            raise ArithmeticError("Training history mass changed")
    return tables, denominator


@cache
def decision(w):
    """Return probe choice and OR responses for the four potential probe pairs."""
    initial, after, gain = s.plan(P, w, 0)
    ask = gain > s.COST
    responses = (
        tuple(y.disjunction for y in after) if ask else (initial.disjunction,) * 4
    )
    if not Q[0] <= w <= Q[-1]:
        raise ValueError("Outside the partition range")
    expected = (int(w <= F(2, 11)), 1, 1, 0) if w > F(281, 2000) else (1,) * 4
    if ask != (w > F(281, 2000)) or responses != expected:
        raise ArithmeticError("Incorrect decision partition")
    return ask, responses


@cache
def conditional(actual, action, reference):
    # Conditional on type the probe is independent of the current errors.
    # Uniform latent bits imply that every observation has probability 1/4.
    # Always choosing OR=1 scores 3/4. Choosing 0 instead at observation
    # 00 changes accuracy by (2*Pr(error pair=00)-1)/4 when done always.
    truth = s.noise(P, actual)
    ask, answers = action
    known, baseline = reference
    zero = sum(m for m, a in zip(truth, answers, strict=True) if not a)
    diff = sum(m for m, a, b in zip(truth, answers, baseline, strict=True) if a != b)
    hit = F(3, 4) + zero * (2 * truth[0] - 1) / 4
    xor = truth[0] + truth[3]
    probes = F(ask, 4)
    return hit, xor, probes, hit - probes * s.COST, F(diff, 4), F(ask != known, 4)


@cache
def evaluate(truth, fit):
    counts = [F(0)] * len(FIELDS)
    for rho, weight in s.histories(HISTORY, P):
        w = s.transfer(rho, truth)
        reference = decision(w)
        action = decision(s.transfer(rho, fit))
        for t, prob in ((F(0), 1 - w), (F(1), w)):
            metrics = conditional(t, action, reference)
            for i, value in enumerate(metrics):
                counts[i] += weight * prob * value
    return tuple(counts)


def _gaps(rows):
    reference = rows["known"]["net"]
    for entry in rows.values():
        entry["regret"] = reference - entry["net"]
        if entry["regret"] < 0:
            raise ArithmeticError("Learned policy beats known q")
    return rows


def study(m, n):
    tables, denominator = allocations(m, n)
    worlds = {}
    for q, table in zip(Q, tables, strict=True):
        rules = {}
        for rule, bins in table.items():
            sums = [F(0)] * len(FIELDS)
            for fitted, mass in bins.items():
                for j, value in enumerate(evaluate(q, fitted)):
                    sums[j] += mass * value
            rules[rule] = {
                k: v / denominator for k, v in zip(FIELDS, sums, strict=True)
            }
        worlds[str(q)] = _gaps(rules)
    mean = _gaps(
        {
            rule: {
                field: sum(world[rule][field] for world in worlds.values()) / len(Q)
                for field in FIELDS
            }
            for rule in RULES
        }
    )
    if any(mean["bayes"]["net"] < mean[name]["net"] for name in ("mode", "ignore")):
        raise ArithmeticError("Inadequate posterior prediction")
    return {
        "m": m,
        "pairs": n,
        "budget": 2 * m * n,
        "priorMean": mean,
        "byTrueQ": worlds,
        "bayesMinusIgnore": mean["bayes"]["net"] - mean["ignore"]["net"],
        "bayesMinusMode": mean["bayes"]["net"] - mean["mode"]["net"],
    }


def report():
    designs = {}
    for m in (1, 4, 16):
        for n in (0, 1, 4, 16, 64, 256):
            if 2 * m * n > 512 or (not n and m != 1):
                continue
            designs[f"m{m}-n{n}"] = study(m, n)
    comparisons = {}
    for budget in (32, 128, 512):
        by_m = {
            str(x["m"]): x["priorMean"]["bayes"]["net"]
            for x in designs.values()
            if x["budget"] == budget
        }
        comparisons[str(budget)] = {
            "bayesNetByM": by_m,
            "middleStrictlyBest": by_m["4"] > max(by_m["1"], by_m["16"]),
            "middleMinusOne": by_m["4"] - by_m["1"],
            "middleMinusSixteen": by_m["4"] - by_m["16"],
        }
    return s._public(
        {
            "probeCost": str(s.COST),
            "testHistory": HISTORY,
            "designs": designs,
            "equalBudget": comparisons,
            "middleAlwaysStrict": all(
                comp["middleStrictlyBest"] for comp in comparisons.values()
            ),
        }
    )


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
