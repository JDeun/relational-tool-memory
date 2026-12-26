"""YARDARM. Fixed audit allocations with unknown reliability in both groups.

For each group, the two-hypothesis policy knows its pair of possible error
rates, but not the true one. The Laplace learner has no such prior knowledge.
The lower bound uses independent least-favourable priors for the two groups
and applies for a fixed allocation only. No deployment labels are reused.
"""

import json
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import lcm

import rtm_repair_memodaydory_gunwale as g

UNCERTAIN = (F(1, 8), g.UNCERTAIN)
CONFIDENT = g.CONFIDENT
WORLDS = tuple(product(UNCERTAIN, CONFIDENT))
type Mix = tuple[F, F, F]


def binomial(n, p):
    """Exact integer counts over a common denominator, including n=0."""
    if n < 0 or not 0 < p < 1:
        raise ValueError("Expected interior rates and nonnegative audit count")
    a, b = p.numerator, p.denominator - p.numerator
    weights = [b**n]
    for k in range(n):
        q, r = divmod(weights[-1] * (n - k) * a, b * (k + 1))
        if r:
            raise ArithmeticError("Nonintegral mass")
        weights.append(q)
    total = p.denominator**n
    if sum(weights) != total:
        raise ArithmeticError("Lost binomial mass")
    return weights, total


@dataclass(frozen=True)
class Certificate:
    boundary: int
    keep_at_boundary: F
    prior_low: F
    lower_bound: F

    def public(self):
        return {
            "boundary": self.boundary,
            "keepAtBoundary": float(self.keep_at_boundary),
            "lowWorldWeight": float(self.prior_low),
            "weightedLowerBound": float(self.lower_bound),
        }


@dataclass(frozen=True)
class Group:
    actions: tuple[Mix, Mix]
    # Each regret already includes the group's deployment frequency 1/2.
    regrets: tuple[F, F]
    certificate: Certificate | None


def losses(p):
    scores = g.utilities(p)
    return tuple((max(scores) - v) / 2 for v in scores)


def _laplace(weights, total, assignment):
    counts = [0] * 3
    for mass, action in zip(weights, assignment, strict=True):
        counts[action] += mass
    return tuple(F(count, total) for count in counts)


def _threshold(low, high, penalties):
    """Balance the two expected losses with at most one randomized count."""
    left, nl = low
    right, nh = high
    a, b = penalties
    scale = lcm(a.denominator, b.denominator)
    # U is loss from calling under the low rate, V from keeping under the high.
    # The common denominator is scale*nl*nh.
    u = [w * int(a * scale) * nh for w in left]
    v = [w * int(b * scale) * nl for w in right]
    gap = sum(u)
    for k, (x, y) in enumerate(zip(u, v, strict=True)):
        if gap <= x + y:
            break
        gap -= x + y
    else:
        raise ArithmeticError("No equalizing threshold")
    keep = F(gap, x + y)

    def mixture(counts, total):
        q = (sum(counts[:k]) + keep * counts[k]) / total
        return q, F(0), 1 - q

    # At the boundary the prior y:(x) makes the two actions tie. Check the
    # minimum loss at every count, not just the boundary. Signal dominates
    # reversing in either world, as checked by the caller.
    bound = 0
    for i, (low_signal, high_keep) in enumerate(zip(u, v, strict=True)):
        signal_cost = y * low_signal
        keep_cost = x * high_keep
        if (i <= k and keep_cost > signal_cost) or (i >= k and signal_cost > keep_cost):
            raise ArithmeticError("Threshold misses a Bayes action")
        bound += min(keep_cost, signal_cost)
    certificate = Certificate(k, keep, F(y, x + y), F(bound, (x + y) * scale * nl * nh))
    return (mixture(left, nl), mixture(right, nh)), certificate


@cache
def policies(n, rates):
    low, high = rates
    low_cost, high_cost = losses(low), losses(high)
    if not (
        low_cost[0] == high_cost[2] == 0
        and low_cost[1] > low_cost[2] > 0
        and high_cost[1] > 0
        and high_cost[0] > 0
    ):
        raise ValueError("Expected distinct keep/signal optima and dominated reverse")
    left = binomial(n, low)
    right = binomial(n, high)
    assignments = g.assignment(n)
    laplace = (_laplace(*left, assignments), _laplace(*right, assignments))
    known, proof = _threshold(left, right, (low_cost[2], high_cost[0]))

    def group(actions, certificate):
        if any(sum(mix) != 1 or min(mix) < 0 for mix in actions):
            raise ArithmeticError("Invalid action probabilities")
        return Group(
            actions,
            (g.average(actions[0], low_cost), g.average(actions[1], high_cost)),
            certificate,
        )

    plain, optimal = group(laplace, None), group(known, proof)
    if optimal.regrets != (proof.lower_bound, proof.lower_bound):
        raise ArithmeticError("Primal regret and weighted lower bound disagree")
    if max(plain.regrets) < proof.lower_bound:
        raise ArithmeticError("Laplace learner beats the lower bound")
    return plain, optimal


@dataclass(frozen=True)
class Result:
    worlds: tuple[g.Outcome, ...]
    worst: F
    uncertain: Group
    confident: Group


def evaluate(uncertain, confident):
    # Independently recompute pooled net utility in each of the four worlds.
    worlds = []
    for (p, q), (a, b) in zip(
        WORLDS, product(uncertain.actions, confident.actions), strict=True
    ):
        u, c = g.utilities(p), g.utilities(q)
        net = (g.average(a, u) + g.average(b, c)) / 2
        oracle = (max(u) + max(c)) / 2
        worlds.append(g.Outcome(net, (a[2] + b[2]) / 2, oracle - net))
    worst = g.envelope(worlds)
    if worst != max(uncertain.regrets) + max(confident.regrets):
        raise ArithmeticError("Worst group contributions do not add")
    if uncertain.certificate is not None:
        # Independence of the two calibration samples under the product
        # prior makes other-group counts irrelevant for each Bayes decision.
        cu, cc = uncertain.certificate, confident.certificate
        prior = product(
            (cu.prior_low, 1 - cu.prior_low), (cc.prior_low, 1 - cc.prior_low)
        )
        weighted = sum(
            x * y * r.regret for (x, y), r in zip(prior, worlds, strict=True)
        )
        if weighted != worst or worst != cu.lower_bound + cc.lower_bound:
            raise ArithmeticError("No joint fixed-allocation certificate")
    return Result(tuple(worlds), worst, uncertain, confident)


def allocation(total, k):
    """Compare the two learning rules with k labels for the confident group."""
    if not 0 <= k <= total:
        raise ValueError("Invalid fixed allocation")
    a, b = policies(total - k, UNCERTAIN)
    c, d = policies(k, CONFIDENT)
    return evaluate(a, c), evaluate(b, d)


def summarize(rows):
    total = len(rows) - 1
    minimum = min(item.worst for item in rows)
    ties = [i for i, row in enumerate(rows) if row.worst == minimum]

    def describe(k):
        row = rows[k]
        result = {
            "auditedConfident": k,
            "auditedUncertain": total - k,
            "worstRegret": float(row.worst),
            "worstGroupContributions": [
                float(max(group.regrets)) for group in (row.uncertain, row.confident)
            ],
            "worlds": [world.public() for world in row.worlds],
        }
        if row.uncertain.certificate is not None:
            result["uncertainCertificate"] = row.uncertain.certificate.public()
            result["confidentCertificate"] = row.confident.certificate.public()
        return result

    return {
        "minimizers": ties,
        "minimax": describe(ties[0]),
        "oneUncertain": describe(total - 1),
        "uncertainOnly": describe(0),
        "half": describe(total // 2),
        "worstByConfidentCount": [float(row.worst) for row in rows],
    }


def study(total):
    rows = [allocation(total, k) for k in range(total + 1)]
    plain, known = zip(*rows, strict=True)
    return {
        "allocationsChecked": len(rows),
        "laplace": summarize(plain),
        "twoHypotheses": summarize(known),
        "strictlyImprovedAllocations": sum(
            opt.worst < base.worst for base, opt in rows
        ),
        "bestRegretReduction": float(
            min(r.worst for r in plain) - min(r.worst for r in known)
        ),
    }


def report():
    return {
        "worldOrderUncertainConfident": [[str(p), str(q)] for p, q in WORLDS],
        "oracleNet": [
            str((max(g.utilities(p)) + max(g.utilities(q))) / 2) for p, q in WORLDS
        ],
        "signalCost": str(g.COST),
        "signalError": str(g.SIGNAL_ERROR),
        "budgets": {str(n): study(n) for n in g.BUDGETS},
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
