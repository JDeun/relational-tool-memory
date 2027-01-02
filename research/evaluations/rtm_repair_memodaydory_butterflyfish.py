"""BUTTERFLYFISH. Exact first crossings for two dependent evidence processes.

Under the null let c=(1-2u)(1-2v). Conditional on past batches and the
current rates, P(X=1)=(1-c)/2 <= 1/2 and P(U=1)=P(V=1)=(1-c^2)/2.
Independent fresh errors at the two devices give independent X1,X2.
For U versus V the probabilities of (1,0) and (0,1) are equal. The
multiplier is 3/2 or 1/2 respectively and one otherwise, of mean one.
For the two X observations the product multiplier has mean
(1/2+P(X=1))^2 <= 1. These conditional bounds survive averaging over
unknown rates, which may change between batches. They require a common
pair of rates within the batch and the stated conditional noise model.
Both cumulative ratios start at one. Their fixed arithmetic mean is a
nonnegative supermartingale by linearity even though both use X1,X2.
Stopping at the first batch crossing of 20 or a finite budget gives
expected stopped value at most one, hence crossing probability <= 1/20.
This also holds for either individual ratio. It does not justify taking
their maximum or choosing the better detector after seeing the reports.
"""

import json
from bisect import bisect_left
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import lcm, prod

ERRORS = (Q(1, 16), Q(1, 4))
DELTAS = tuple(Q(i, 4) for i in range(5))
BUDGETS = (64, 128, 256)
UNIT = 8
LIMIT = 20
RULES = ("mixture", "discordant", "x")


def rates(u, v, delta):
    if not (0 <= u < Q(1, 2) and 0 <= v < Q(1, 2) and 0 <= delta <= 1):
        raise ValueError("invalid rates")
    c = (1 - 2 * u) * (1 - 2 * v)
    x = u + v - 2 * u * v + delta * c
    y, z = 2 * u * (1 - u), 2 * v * (1 - v)
    if y + z - 2 * y * z != (1 - c * c) / 2:
        raise ArithmeticError("reference rate")
    return x, y, z


def increments(x, y, z):
    """Keep X1+X2, U-only success and V-only failure jointly, not independently."""
    law = {}
    for bits in product((0, 1), repeat=4):
        p = prod(r if b else 1 - r for b, r in zip(bits, (x, x, y, z), strict=True))
        a, b, d, e = bits
        u, v = a ^ b, d ^ e
        k = (a + b, int(u > v), int(v > u))
        law[k] = law.get(k, Q()) + p
    if sum(law.values()) != 1:
        raise ArithmeticError("invalid transition law")
    ref = y + z - 2 * y * z
    for (k, i, j), value in law.items():
        px = ((1 - x) ** 2, 2 * x * (1 - x), x * x)[k]
        pv = ref if j or (k == 1 and not i) else 1 - ref
        if value != px * pv:
            raise ArithmeticError("batch expansion")
    return law


def pack(count, yes, no, rounds):
    # Neither low digit can carry when adding a legal batch increment.
    return ((rounds + 1) * yes + no) * (2 * rounds + 1) + count


def steps(rule, law, rounds):
    if rule not in RULES:
        raise ValueError("unknown detector")
    reduced = {}
    for (x, i, j), p in law.items():
        key = pack(
            0 if rule == "discordant" else x,
            0 if rule == "x" else i,
            0 if rule == "x" else j,
            rounds,
        )
        reduced[key] = reduced.get(key, Q()) + p
    den = lcm(*(p.denominator for p in reduced.values()))
    changes = tuple(sorted((k, int(den * p)) for k, p in reduced.items() if p))
    if sum(w for _, w in changes) != den:
        raise ArithmeticError("lost integer mass")
    return den, changes


@cache
def crossing_mask(rule, rounds, t):
    """Exact integer thresholds for all reachable states at batch t.

    X likelihood = 3^count / 2^(2t), discordance = 3^yes / 2^(yes+no).
    For fixed discordance counts crossing is monotone in count.
    """
    width = 2 * rounds + 1
    flags = bytearray(width * (rounds + 1) ** 2)
    powers = [3**i for i in range(width)]
    threshold = LIMIT << (2 * t)
    for yes in range(t + 1):
        for no in range(t + 1 - yes):
            d = powers[yes] << (2 * t - yes - no)
            if rule == "discordant":
                minimum = 0 if d >= threshold else width
            elif rule == "x":
                minimum = bisect_left(powers, threshold)
            elif rule == "mixture":
                minimum = bisect_left(powers, 2 * threshold - d)
            else:
                raise ValueError("unknown detector")
            if minimum < width:
                start = pack(0, yes, no, rounds)
                flags[start + minimum : start + width] = bytes([1]) * (width - minimum)
    return bytes(flags)


@cache
def propagate(rule, den, changes, budgets):
    """Live integer masses at t have the common denominator den**t."""
    rounds = max(budgets) // UNIT
    live = {0: 1}
    surviving = scale = 1
    stopped = paid = cost_on_stopped = 0
    out = []
    for t in range(1, rounds + 1):
        # A whole batch is charged before either likelihood is checked.
        paid = (paid + UNIT * surviving) * den
        scale *= den
        barrier = crossing_mask(rule, rounds, t)
        next_live = {}
        first = 0
        for state, mass in live.items():
            for change, weight in changes:
                dest = state + change
                added = mass * weight
                if barrier[dest]:
                    first += added
                else:
                    next_live[dest] = next_live.get(dest, 0) + added
        stopped = stopped * den + first
        cost_on_stopped = cost_on_stopped * den + t * UNIT * first
        live = next_live
        surviving = sum(live.values())
        if (
            surviving + stopped != scale
            or cost_on_stopped + surviving * t * UNIT != paid
        ):
            raise ArithmeticError("absorption mass or cost mismatch")
        if t * UNIT in budgets:
            out.append((t * UNIT, Q(stopped, scale), Q(paid, scale)))
    return tuple(out)


def evaluate(rule, law, budgets):
    if not budgets or any(b <= 0 or b % UNIT for b in budgets):
        raise ValueError("budgets must pay for whole batches")
    den, changes = steps(rule, law, max(budgets) // UNIT)
    return propagate(rule, den, changes, tuple(budgets))


def setting(u, v, delta):
    x, y, z = rates(u, v, delta)
    law = increments(x, y, z)
    row = {
        "u": u,
        "v": v,
        "delta": delta,
        "p_x": x,
        "p_u": 2 * x * (1 - x),
        "p_v": y + z - 2 * y * z,
    }
    for rule in RULES:
        scores = evaluate(rule, law, BUDGETS)
        if delta == 0 and any(chance > Q(1, LIMIT) for _, chance, _ in scores):
            raise ArithmeticError("violated null bound")
        row[rule] = {
            str(b): {
                "probability": chance,
                "expected_checks": cost,
                "probability_decimal": float(chance),
                "expected_checks_decimal": float(cost),
            }
            for b, chance, cost in scores
        }
    return row


def audit():
    cases = [setting(*params) for params in product(ERRORS, ERRORS, DELTAS)]
    maxima = {
        rule: {
            str(b): max(
                r[rule][str(b)]["probability"] for r in cases if r["delta"] == 0
            )
            for b in BUDGETS
        }
        for rule in RULES
    }
    return {
        "checks_per_batch": UNIT,
        "threshold": LIMIT,
        "initial_ratios": [1, 1],
        "null_bound": Q(1, LIMIT),
        "maximum_null_probability": maxima,
        "cases": cases,
        "proof": __doc__,
        "note": "Probability of at least one crossing by the budget. Detection is checked only at complete batches. All three rules pay for the same eight checks per batch.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )
