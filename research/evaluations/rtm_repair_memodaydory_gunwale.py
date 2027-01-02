"""GUNWALE. Selective calibration labels and indistinguishable environments.

A calibration audit reveals the true error. A deployment request only
obtains a noisy error bit. Budgets count the former, net utility charges
the latter. All comparisons use fractions, with floats only for reporting.
"""

import json
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from math import comb

UNCERTAIN = F(3, 8)
CONFIDENT = (F(1, 16), F(5, 8))
COST = F(1, 64)
SIGNAL_ERROR = F(1, 4)
ACTIONS = ("keep", "reverse", "signal")
BUDGETS = (8, 32, 128)


def utilities(p):
    """The sensor reports the current error bit, not the final answer."""
    return (1 - p, p, 1 - SIGNAL_ERROR - COST)


def action(n, k):
    if not 0 <= k <= n:
        raise ValueError("Invalid calibration counts")
    if n == 0:
        return 0
    u = utilities(F(k + 1, n + 2))
    return u.index(max(u))


@cache
def assignment(n):
    return tuple(action(n, k) for k in range(n + 1))


@cache
def learned(n, p):
    """Exact action probabilities integrating over the audited error count."""
    if n < 0 or not 0 <= p <= 1:
        raise ValueError("Invalid group size or error probability")
    a = p.numerator
    b = p.denominator - a
    weights = [0, 0, 0]
    for k, choice in enumerate(assignment(n)):
        weights[choice] += comb(n, k) * a**k * b ** (n - k)
    denominator = p.denominator**n
    if sum(weights) != denominator:
        raise ArithmeticError("Group probability mass changed")
    return tuple(F(count, denominator) for count in weights)


def average(mix, values):
    return sum(q * v for q, v in zip(mix, values, strict=True))


@dataclass(frozen=True)
class Outcome:
    net: F
    requests: F
    regret: F

    def public(self):
        return {
            "net": float(self.net),
            "accuracy": float(self.net + COST * self.requests),
            "requestRate": float(self.requests),
            "regret": float(self.regret),
        }


def evaluate(uncertain, confident, p):
    """Marginal action probabilities suffice by linearity of deployment utility."""
    u, c = utilities(UNCERTAIN), utilities(p)
    net = (average(uncertain, u) + average(confident, c)) / 2
    requests = (uncertain[2] + confident[2]) / 2
    oracle = (max(u) + max(c)) / 2
    if net > oracle:
        raise ArithmeticError("Utility above oracle")
    return Outcome(net, requests, oracle - net)


def allocation(total, audited_confident):
    if not 0 <= audited_confident <= total:
        raise ValueError("Allocation outside budget")
    uncertain = learned(total - audited_confident, UNCERTAIN)
    return tuple(
        evaluate(uncertain, learned(audited_confident, p), p) for p in CONFIDENT
    )


def envelope(rows):
    return max(r.regret for r in rows)


def minimax_without_labels():
    """Primal and dual certificates when confident-group errors are unseen.

    Every uncertain-only log has identical likelihood under the two worlds.
    Any history-dependent action thus induces the SAME randomized mixture in
    the confident group. The uncertain group can only add nonnegative regret.
    """

    def losses(p):
        values = utilities(p)
        return tuple((max(values) - v) / 2 for v in values)

    low, high = map(losses, CONFIDENT)
    # Reverse is dominated by the sensor in both worlds. Keep incurs
    # loss only in the high world, the sensor only in the low world.
    if (
        low[0]
        or high[2]
        or not (low[1] > low[2] > 0 and high[1] > high[2] and high[0] > 0)
    ):
        raise ArithmeticError("Unexpected action ordering")
    delta = low[2] + high[0]
    keep = low[2] / delta
    policy = (keep, F(0), 1 - keep)
    prior = (1 - keep, keep)
    # Any mixture's maximum regret >= prior-weighted regret >= min over
    # pure actions. The equalizing policy attains this bound in both worlds.
    dual = tuple(average(prior, col) for col in zip(low, high, strict=True))
    bound = min(dual)
    uncertain = (F(0), F(0), F(1))
    rows = tuple(evaluate(uncertain, policy, p) for p in CONFIDENT)
    if not all(r.regret == bound for r in rows):
        raise ArithmeticError("Randomized lower bound not attained")
    pure = tuple(max(col) for col in zip(low, high, strict=True))
    return bound, {
        "bestDeterministicWorstRegret": str(min(pure)),
        "minimaxRegret": str(bound),
        "uncertainAction": "signal",
        "confidentMix": dict(zip(ACTIONS, map(str, policy), strict=True)),
        "worldWeights": dict(zip(map(str, CONFIDENT), map(str, prior), strict=True)),
        "weightedConfidentLoss": dict(zip(ACTIONS, map(str, dual), strict=True)),
        "worlds": worlds(rows),
    }


def worlds(rows):
    return {str(p): row.public() for p, row in zip(CONFIDENT, rows, strict=True)}


def study(total, bound):
    candidates = [allocation(total, k) for k in range(total + 1)]
    worst = [envelope(rows) for rows in candidates]
    best = min(worst)
    ties = [k for k, v in enumerate(worst) if v == best]

    def describe(k):
        rows = candidates[k]
        return {
            "auditedConfident": k,
            "auditedUncertain": total - k,
            "worlds": worlds(rows),
            "worstRegret": float(worst[k]),
            "belowNoConfidentAuditBound": worst[k] < bound,
            "regretReductionVsUncertainOnly": float(worst[0] - worst[k]),
            "regretReductionVsRandomizedBound": float(bound - worst[k]),
        }

    if worst[0] < bound:
        raise ArithmeticError("Unseen group beat information bound")
    return {
        "allocationsChecked": len(candidates),
        "minimizers": ties,
        "uncertainOnly": describe(0),
        "half": describe(total // 2),
        "minimax": describe(ties[0]),
        "byConfidentCount": {
            "worstRegret": [float(v) for v in worst],
            "belowBound": [k for k, v in enumerate(worst) if v < bound],
        },
    }


def report():
    bound, certificate = minimax_without_labels()
    return {
        "cost": str(COST),
        "signalError": str(SIGNAL_ERROR),
        "uncertainError": str(UNCERTAIN),
        "oracleNet": {
            str(p): str((max(utilities(UNCERTAIN)) + max(utilities(p))) / 2)
            for p in CONFIDENT
        },
        "noConfidentAudit": certificate,
        "noLabelsFallback": worlds(allocation(0, 0)),
        "budgets": {str(n): study(n, bound) for n in BUDGETS},
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
