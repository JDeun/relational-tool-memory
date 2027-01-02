"""GOPHER. Exact audit-binomial decisions and expected deployment value."""

import json
import sys
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction as Q
from math import ceil
from pathlib import Path

SIZES = (16, 64, 256, 1024, 4096)
RATES = (Q(1, 4), Q(7, 15), Q(1, 2), Q(33, 64), Q(3, 4), Q(1))
ALPHA = Q(1, 200)
BASE = Q(3, 4)
AUDIT = RESET = Q(1, 1024)
FIRST = Q(1, 16384)
NEGATIVE = Q(13, 32)
DROP = Q(1, 8)


def decimal(x):
    """Convert only at output. Tiny nonzero tails retain their exponent."""
    with localcontext() as ctx:
        ctx.prec = 15
        ctx.rounding = ROUND_HALF_EVEN
        return str(Decimal(x.numerator) / Decimal(x.denominator))


def tails(n, p):
    """Stream k and the integer numerator of Pr(K >= k), largest k first."""
    p = Q(p)
    if n < 1 or not 0 <= p <= 1:
        raise ValueError("invalid binomial parameters")
    a, b = p.numerator, p.denominator
    total = 0
    mass = a**n
    yield n + 1, total
    for k in range(n, -1, -1):
        total += mass
        yield k, total
        if k and a:
            mass, remainder = divmod(mass * k * (b - a), (n - k + 1) * a)
            if remainder:
                raise ArithmeticError("nonintegral binomial numerator")
        elif k == 1:
            mass = 1  # p=0, denominator=1
    if total != b**n:
        raise ArithmeticError("missing binomial mass")


def critical(n, null, alpha=ALPHA):
    """The upper tail is monotone in p, so the boundary is least favorable."""
    if not 0 < alpha < 1:
        raise ValueError("invalid level")
    scale = null.denominator**n
    previous = 0
    for k, numerator in tails(n, null):
        if numerator * alpha.denominator > scale * alpha.numerator:
            return k + 1, Q(previous, scale), Q(numerator, scale)
        previous = numerator
    raise ArithmeticError("empty rejection boundary")


def probabilities(n, p, cutoffs):
    """Return exact masses for stages 0, 1 and 2 for each pair of cutoffs."""
    scale = p.denominator**n
    needed = {k for pair in cutoffs.values() for k in pair}
    if not needed <= set(range(1, n + 2)):
        raise ValueError("cutoffs must be in 1..n+1")
    nums = {k: v for k, v in tails(n, p) if k in needed}
    rows = {}
    for method, (low, high) in cutoffs.items():
        if high < low:
            raise ValueError("non-nested rejection regions")
        rows[method] = tuple(
            Q(x, scale) for x in (scale - nums[low], nums[low] - nums[high], nums[high])
        )
    return rows


def operating(p):
    """Conditional on a reset sign branch being enabled, include its mass.

    The two disagreement probabilities for one ordered sign pair are 15p/64
    and 7/64. The reward changes are +1/8 and -1/8 respectively, with equal
    environment priors. The reset fee still depends on the first sign.
    """
    if not 0 <= p <= 1:
        raise ValueError("invalid strong freshness")
    branch = (15 * p - 7) * Q(1, 1024)
    return (
        BASE,
        BASE + branch - FIRST - NEGATIVE * RESET,
        BASE + 2 * branch - FIRST - RESET,
    )


def amortize(gain, audit):
    """Count positive deployments required to match and strictly beat fallback."""
    if gain <= 0:
        return (1 if gain == audit == 0 else None), None
    return max(1, ceil(audit / gain)), 1 + audit // gain


def performance(masses, p, audit):
    net = operating(p)
    best = net.index(max(net))
    expected = sum(w * v for w, v in zip(masses, net, strict=True))
    first = masses[1] + masses[2]
    resets = NEGATIVE * masses[1] + masses[2]
    fees = FIRST * first + RESET * resets
    gain = expected - BASE
    equal, better = amortize(gain, audit)
    return {
        "oracle_stage": best,
        "too_high": decimal(sum(masses[best + 1 :])),
        "too_high_strict_loss": decimal(
            sum(masses[i] for i in range(best + 1, 3) if net[i] < net[best])
        ),
        "too_low": decimal(sum(masses[:best])),
        "expected_first_checks": decimal(first),
        "expected_resets": decimal(resets),
        "accuracy": decimal(expected + fees),
        "operating_fees": decimal(fees),
        "net": decimal(expected),
        "score": decimal(100 * expected),
        "gain": decimal(gain),
        "events_to_match": equal,
        "events_to_beat": better,
    }


def study(n, thresholds, rates):
    tests = [critical(n, u) for u in thresholds]
    cuts = {
        "exact": tuple(k for k, _, _ in tests),
        "plugin": tuple(1 + (n * u) // 1 for u in thresholds),
        "ban": (n + 1, n + 1),
    }
    rows = {}
    for p in rates:
        choices = probabilities(n, p, cuts)
        rows[str(p)] = {}
        for method, masses in choices.items():
            cost = AUDIT * n if method != "ban" else Q(0)
            base = performance(masses, p, cost)
            if method == "exact" and sum(masses[base["oracle_stage"] + 1 :]) > ALPHA:
                raise ArithmeticError("nested test exceeds its nominal stationary size")
            rows[str(p)][method] = {
                "stage_probabilities": list(map(decimal, masses)),
                "audit_cost": str(cost),
                "stationary": base,
                "drop": performance(masses, p - DROP, cost),
            }
    return {
        "cutoffs": cuts,
        "null_tails": [
            {"at_cutoff": decimal(at), "one_below": decimal(below)}
            for _, at, below in tests
        ],
        "rows": rows,
    }


def evaluate(hare):
    lower, upper = map(Q, hare["thresholds"])
    if not DROP <= lower < upper <= 1:
        raise ValueError("invalid HARE thresholds")
    for i, p in enumerate((lower, upper)):
        net = operating(p)
        if net[i] != net[i + 1] or net[i] != max(net):
            raise ArithmeticError("HARE threshold inconsistent with stage values")
    rates = sorted({*RATES, lower, upper})
    return {
        "thresholds": [str(lower), str(upper)],
        "alpha_per_test": str(ALPHA),
        "drop": str(DROP),
        "stages": ["fallback", "reset_if_negative", "always_reset"],
        "net_by_stage": {
            str(p): list(map(str, operating(p)))
            for p in sorted(set(rates) | {p - DROP for p in rates})
        },
        "samples": {str(n): study(n, (lower, upper), rates) for n in SIZES},
        "scope": {
            "cutoffs": "Promote at count >= cutoff. n+1 is unreachable. Ties in net favor the lower stage.",
            "decisions": "Trust only after disagreement. Strong audit draws are independent. Weak freshness is one.",
            "too_high": "Above the lowest optimal stage at deployment freshness. Strict loss excludes ties.",
            "drift": "Reuse the original audit and cutoffs after a drop in deployment freshness.",
            "net": "Per deployment after operating fees. Score is 100 times net. Audit is paid separately once.",
            "events": "Minimum positive deployments in expectation versus 3/4 after fixed audit cost. Null if unreachable.",
            "precision": "Exact rational decisions and comparisons. Decimal summaries have 15 significant digits.",
        },
    }


if __name__ == "__main__":
    out = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(out, sort_keys=True, separators=(",", ":")))
