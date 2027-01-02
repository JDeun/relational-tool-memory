"""SPADEFISH. Exact first-passage probabilities for two sequential detectors.

Under the old wiring, conditional on past data, X and Y are independent
Bernoulli variables of the same rate when the four checks have independent,
equal error probabilities. Thus (X,Y)=(1,0) and (0,1) are equally probable.
On discordance a bet at alternative q multiplies wealth by 2q or 2(1-q);
on agreement it multiplies by one. Its conditional mean factor is one.
The equal mixture of two such likelihood ratios is a nonnegative martingale
starting at one. Stop at its first crossing of 20 or the budget, whichever
comes first. Its expectation is still one by bounded stopping. Every crossing
contributes at least 20, so the null crossing probability is at most 1/20.
The same proof with a supermartingale applies to X alone only if its null
success rate is at most the assumed 7/32 (among the rates tested here).
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import lcm

ERRORS = (Q(1, 16), Q(1, 8), Q(1, 4), Q(3, 8))
SHARES = (Q(), Q(1, 4), Q(1, 2), Q(1))
BUDGETS = (64, 128, 256)
THRESHOLD = 20
COST = {"x": 2, "discordant": 4}
BOUND = Q(1, THRESHOLD)


def rates(error, delta):
    if not (0 <= error <= 1 and 0 <= delta <= 1):
        raise ValueError("invalid error or sharing probability")
    y = 2 * error * (1 - error)
    x = y + delta * (1 - 2 * error) ** 2
    return x, y


def law(rule, x, y):
    """Positive, negative, skipped. Even a skipped update consumes four checks."""
    if rule == "x":
        return x, 1 - x, Q()
    if rule != "discordant":
        raise ValueError("unknown rule")
    return x * (1 - y), (1 - x) * y, x * y + (1 - x) * (1 - y)


def integers(prob):
    den = lcm(*(q.denominator for q in prob))
    weights = tuple(int(q * den) for q in prob)
    if min(weights) < 0 or sum(weights) != den:
        raise ArithmeticError("invalid transition law")
    return den, weights


@cache
def crosses(rule, yes, no):
    """Compare the mixture of cumulative likelihood ratios, not a product of averages."""
    if rule == "x":
        # Common denominators for null and alternative rates are 32.
        return 16 ** (yes + no) + 25**yes * 7**no >= 2 * THRESHOLD * 7**yes * 25**no
    if rule != "discordant":
        raise ValueError("unknown rule")
    # Null and alternatives have success numerators 4, 6, 7 over 8.
    return 6**yes * 2**no + 7**yes >= 2 * THRESHOLD * 4 ** (yes + no)


def passage(rule, prob, budgets):
    """Propagate integer masses. At step t the sole denominator is base**t."""
    unit = COST[rule]
    if not budgets or any(b <= 0 or b % unit for b in budgets):
        raise ValueError("each budget must fit a whole number of tools")
    base, (up, down, skip) = integers(prob)
    live = {(0, 0): 1}
    denominator = survivors = 1
    absorbed = paid = stopped_cost = 0
    output = {}
    for spent in range(unit, max(budgets) + 1, unit):
        # Every surviving path pays once before seeing this tool's outcomes.
        paid = (paid + unit * survivors) * base
        denominator *= base
        following = {}
        first = 0
        for (yes, no), mass in live.items():
            if skip:
                following[yes, no] = following.get((yes, no), 0) + mass * skip
            for i, j, weight in ((yes + 1, no, up), (yes, no + 1, down)):
                if not weight:
                    continue
                if crosses(rule, i, j):
                    first += mass * weight
                else:
                    following[i, j] = following.get((i, j), 0) + mass * weight
        live = following
        survivors = sum(live.values())
        absorbed = absorbed * base + first
        stopped_cost = stopped_cost * base + first * spent
        if survivors + absorbed != denominator:
            raise ArithmeticError("first-passage mass not conserved")
        if paid != stopped_cost + spent * survivors:
            raise ArithmeticError("expected cost differs from stop-time sum")
        if spent in budgets:
            output[spent] = (Q(absorbed, denominator), Q(paid, denominator))
    return output


def describe(outcomes):
    return {
        str(budget): {
            "probability": str(prob),
            "expected_checks": str(cost),
            "probability_decimal": float(prob),
            "expected_checks_decimal": float(cost),
        }
        for budget, (prob, cost) in outcomes.items()
    }


def audit():
    cases = []
    violations = {rule: {str(b): [] for b in BUDGETS} for rule in COST}
    for error, delta in product(ERRORS, SHARES):
        x, y = rates(error, delta)
        row = {"error": str(error), "delta": str(delta), "p_x": str(x), "p_y": str(y)}
        for rule in COST:
            probabilities = law(rule, x, y)
            outcomes = passage(rule, probabilities, BUDGETS)
            if delta == 0:
                for budget, (chance, _) in outcomes.items():
                    if chance > BOUND:
                        violations[rule][str(budget)].append(str(error))
                        if rule == "discordant" or x <= Q(7, 32):
                            raise ArithmeticError("violated null guarantee")
            row[rule] = describe(outcomes)
        cases.append(row)
    return {
        "cases": cases,
        "threshold": THRESHOLD,
        "null_bound": str(BOUND),
        "violating_null_error_rates": violations,
        "checks_per_tool": COST,
        "null_proof": __doc__,
        "note": "The budget is in individual checks. Probabilities count any crossing up to the budget. Fractions determine all comparisons.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
