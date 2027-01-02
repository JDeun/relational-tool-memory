"""PERIGEE. Learn a common switch rate from independent pairs of checks."""

import json
from fractions import Fraction as Q
from math import fsum

import rtm_repair_memodaydory_nadir as n
import rtm_repair_memodaydory_zenith as z

PAIRS = (0, 8, 32, 128, 512)
DEN = 50**2


def difference(h):
    # With a uniform first cause, average the two ordered possibilities
    # conditional on staying or switching. Both unequal bit orders count.
    stay = 49 * 1 + 37 * 13
    switch = 49 * 13 + 37 * 1
    numerator = stay + (switch - stay) * h
    if not 0 <= h <= 1 or numerator.denominator != 1:
        raise ValueError("rate outside the common integer grid")
    return int(numerator)


def weights(rates, pairs):
    """Binomial masses across rates for each count, denominator DEN**pairs."""
    if pairs < 0:
        raise ValueError("negative pair count")
    nums = tuple(map(difference, rates))
    row = tuple((DEN - x) ** pairs for x in nums)
    yield row
    for k in range(pairs):
        row = tuple(
            w * (pairs - k) * x // ((k + 1) * (DEN - x))
            for w, x in zip(row, nums, strict=True)
        )
        yield row


def cases(histories, rates, pairs):
    """Joint mass of U, D and the most likely rate for each observation."""
    if pairs is None:
        # Known-rate ceiling: the rate is itself observed.
        for states in histories:
            for u, d in states:
                yield u, d, u + d
        return

    for row in weights(rates, pairs):
        for states in histories:
            u = d = best = 0
            for (x, y), w in zip(states, row, strict=True):
                a, b = x * w, y * w
                u += a
                d += b
                best = max(best, a + b)
            yield u, d, best


def measure(book, histories, rates, pairs):
    totals = [sum(u + d for u, d in group) for group in zip(*histories, strict=True)]
    if len(totals) != len(rates) or len(set(totals)) != 1:
        raise ArithmeticError("current histories need a common denominator")
    denominator = sum(totals) * DEN ** (pairs or 0)
    mass = correct = rate_correct = hits = checks = audit = value = 0
    squared = []
    for u, d, best in cases(histories, rates, pairs):
        mass += u + d
        correct += max(u, d)
        rate_correct += best
        # Expected conditional squared error is p(1-p). Factor its weighted
        # contribution into two bounded ratios to avoid overflow.
        squared.append((u / (u + d)) * (d / denominator))
        hu, cu, au, vu, hd, cd, ad, vd = book.raw(Q(u, u + d))
        hits += u * hu + d * hd
        checks += u * cu + d * cd
        audit += u * au + d * ad
        value += u * vu + d * vd
    scale = denominator * book.mass
    if mass != denominator or value != hits - checks - audit - scale:
        raise ArithmeticError("probability mass or prediction pricing")
    return {
        "accuracy": Q(correct, mass),
        "rate_accuracy": Q(rate_correct, mass),
        "brier": fsum(squared),
        "H": Q(hits, 128 * scale),
        "checks": Q(checks, scale),
        "audit": Q(audit, scale),
        "net": Q(value, 128 * scale),
    }


def repetitions(cost, gain):
    """First counts reaching and strictly exceeding the additional cost."""
    if cost < 0 or gain < 0:
        raise ValueError("expected nonnegative cost and gain")
    if not gain:
        return (None if cost else 0), None
    n, remainder = divmod(cost, gain)
    return n + bool(remainder), n + 1


def evaluate(book, histories, rates, counts):
    if not counts or counts[0] != 0 or tuple(sorted(counts)) != tuple(counts):
        raise ValueError("start with the no-extra-information baseline")
    known = measure(book, histories, rates, None)
    rows = []
    for pairs in counts:
        row = measure(book, histories, rates, pairs)
        for metric in ("accuracy", "rate_accuracy", "net"):
            if row[metric] > known[metric] or (rows and row[metric] < rows[-1][metric]):
                raise ArithmeticError("more observations hurt an optimal decision")
        gain = row["net"] - rows[0]["net"] if rows else Q(0)
        extra = Q(2 * pairs, 128)
        cover, strict = repetitions(extra, gain)
        rows.append(
            {
                "pairs": pairs,
                **row,
                "gain": gain,
                "gap_to_known": known["net"] - row["net"],
                "extra_cost": extra,
                "break_even": cover,
                "first_profit": strict,
            }
        )
    return {"known": known, "rows": rows}


def study():
    histories = [
        tuple(states[h] for h in z.RATES)
        for t, states, _, _ in n.prefixes(z.RATES, n.STEPS)
        if t == n.STEPS
    ]
    if len(histories) != 2**n.STEPS:
        raise ArithmeticError("missing current sequence")
    return {
        "study": "PERIGEE",
        "rates": tuple(map(str, z.RATES)),
        "pair_difference": [Q(difference(h), DEN) for h in z.RATES],
        "common_cost": Q(n.STEPS, 128),
        "prior": "Uniform shared rate. Each external history restarts independently. Only the number of unequal pairs and current eight bits are observed.",
        "scores": "Accuracy and Brier concern U. MAP ties go to U. Rate accuracy is MAP for the shared rate. H, checks, audit and net refer to one final F prediction.",
        "baseline": "Zero pairs ignores external histories. Known observes the true rate. Net excludes both common and external calibration costs.",
        "recovery": "Gain is net minus zero-pair net. Break even covers the extra cost. First profit strictly exceeds it. Requests share the final cause without sharing answers. Null means no finite count.",
        "precision": "Integer posterior masses and decision comparisons. Brier uses double-precision weighted summation. Other fractions convert only for JSON.",
        **evaluate(z.compile_book(), histories, z.RATES, PAIRS),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=float, sort_keys=True, separators=(",", ":")))
