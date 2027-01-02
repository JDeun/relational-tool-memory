"""KOI. Tight finite-horizon bounds on the value of always buying a noisy bit."""

import json
from fractions import Fraction as Q
from functools import cache
from typing import NamedTuple

FLIP = Q(7, 16)
K = Q(3, 4)
DECAY = 1 - 2 * FLIP
COSTS = (Q(7, 32), Q(13, 40), Q(167, 512))


def advance_bound(b):
    """Positive report after a positive extreme. A skip only multiplies by decay."""
    return DECAY * (b + K) / (1 + K * b)


def evolve(p):
    return FLIP + (1 - 2 * FLIP) * p


@cache
def paid_branches(p):
    # Work in probability coordinates separately from the proposed mean bound.
    # Each tuple contains report mass, joint MAP success mass and next prior.
    out = []
    for correct_if_positive in (Q(7, 8), Q(1, 8)):
        pos = p * correct_if_positive
        neg = (1 - p) * (1 - correct_if_positive)
        mass = pos + neg
        out.append((mass, max(pos, neg), evolve(pos / mass)))
    return tuple(out)


class Policy(NamedTuple):
    net: Q
    checks: Q


def prefer(skip, check):
    return check if check.net > skip.net else skip


@cache
def bellman(p, n, cost):
    if n < 0 or cost < 0 or not 0 <= p <= 1:
        raise ValueError("invalid decision problem")
    if n == 0:
        return Policy(Q(), Q())
    # Guesses affect expected hits only. They never reveal the hidden sign.
    tail = bellman(evolve(p), n - 1, cost)
    skip = Policy(max(p, 1 - p) + tail.net, tail.checks)
    value = -cost
    calls = Q(1)
    for mass, right, after in paid_branches(p):
        future = bellman(after, n - 1, cost)
        value += right + mass * future.net
        calls += mass * future.checks
    return prefer(skip, Policy(value, calls))


def reachable(n):
    # Count full action/report prefixes, including skips with no outcome.
    counts = {Q(1, 2): 1}
    bound = Q()
    for j in range(n):
        extreme = max(abs(2 * p - 1) for p in counts)
        if (
            extreme != bound
            or (1 + bound) / 2 not in counts
            or sum(counts.values()) != 3**j
        ):
            raise ArithmeticError("reachable extreme or count mismatch")
        if extreme >= K:
            raise ArithmeticError("paid reply need not determine guess")
        yield j, bound, len(counts)
        new = {}
        for p, multiplicity in counts.items():
            for q in (evolve(p), *(z[2] for z in paid_branches(p))):
                new[q] = new.get(q, 0) + multiplicity
        counts = new
        bound = advance_bound(bound)


def compare(n, b, cost):
    optimum = bellman(Q(1, 2), n, cost)
    always = n * (Q(7, 8) - cost)
    gap = optimum.net - always
    margin = K - 2 * cost - b
    if gap < 0 or (gap == 0) != (margin >= 0):
        raise ArithmeticError("always-pay criterion failed")
    # At equality the last decision on an all-positive history is indifferent.
    if (optimum.checks == n) != (margin > 0):
        raise ArithmeticError("unexpected tie behavior")
    return {
        "cost": str(cost),
        "threshold": str(K - 2 * cost),
        "always": str(always),
        "optimal": str(optimum.net),
        "advantage_over_always": str(gap),
        "optimal_checks": str(optimum.checks),
        "loose_sufficient": K - 2 * cost >= DECAY,
        "always_optimal": margin >= 0,
        "boundary_tie": margin == 0,
        "last_check_minus_skip_at_extreme": str(margin / 2),
    }


def infinite_certificate(cost):
    # The fixed point b solves K b²+(1−DECAY)b−DECAY K=0. On [0,1] the
    # polynomial is increasing, so the rational threshold can be tested exactly.
    threshold = K - 2 * cost
    residual = K * threshold**2 + (1 - DECAY) * threshold - DECAY * K
    result = {
        "threshold": str(threshold),
        "polynomial": str(residual),
        "covers_limit": threshold >= 0 and residual >= 0,
    }
    if not result["covers_limit"]:
        # After any possible starting prior |m|<=DECAY, a short run of +
        # reports can make the next skipped check strictly better. Resume paid
        # guesses thereafter; they always follow the current report here.
        low = -DECAY
        for length in range(1, 65):
            low = advance_bound(low)
            if low > threshold:
                probability = ((1 - K) / 2) ** length
                result.update(
                    positive_run=length,
                    lower_mean=str(low),
                    block_average_gain_floor=str(
                        probability * (low - threshold) / (2 * (length + 1))
                    ),
                )
                break
        else:
            raise ArithmeticError("no finite witness")
    return result


def study():
    rows = []
    for j, b, count in reachable(8):
        n = j + 1
        boundary = (K - b) / 2
        rows.append(
            {
                "horizon": n,
                "prefixes": 3**j,
                "distinct_priors": count,
                "bound": str(b),
                "boundary": compare(n, b, boundary),
                "costs": {str(c): compare(n, b, c) for c in COSTS},
            }
        )
    return {
        "flip": str(FLIP),
        "correlation": str(K),
        "decay": str(DECAY),
        "cases": rows,
        "limit": {str(c): infinite_certificate(c) for c in COSTS},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
