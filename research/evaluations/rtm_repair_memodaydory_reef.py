"""REEF. Exact value of convention history with perfect conditional semantics.

No dataset, model, or generator. The four signal strata have equal mass.
Each posterior and policy comparison uses rational arithmetic. The CLI emits
reduced fraction strings so that a public replay can be compared bytewise.
"""

import json
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb

if __package__:
    from . import rtm_repair_memodaydory_cove_exact as cove
else:
    import rtm_repair_memodaydory_cove_exact as cove

HALF = F(1, 2)
ACTIONS = ("E0", "E1", "W", "C", "skip")
SIGNALS = {"10": F(1, 10), "30": F(3, 10), "50": HALF, "80": F(4, 5)}
FIXED = {"trust": F(1, 10), "ignore": HALF, "reverse": F(9, 10)}
POLICIES = (*FIXED, "adaptive")
# Entries are P(R=1 | C=0), P(R=1 | C=1). Resolved corrections also
# depend on C, so the two abbreviation directions have twice the mass.
ROLES = {(0, 0): F(1, 6), (1, 1): F(1, 6), (0, 1): F(1, 3), (1, 0): F(1, 3)}


@lru_cache(maxsize=32)
def history(count, error):
    """Probability of seeing count, and posterior P(bit=1) given count."""
    if (
        type(count) is not int
        or not 0 <= count <= 3
        or type(error) is not F
        or not 0 < error < 1
    ):
        raise ValueError(
            "Expected three past trials with a rational, nondegenerate channel"
        )
    zeros = error**count * (1 - error) ** (3 - count)
    ones = (1 - error) ** count * error ** (3 - count)
    return HALF * comb(3, count) * (zeros + ones), ones / (zeros + ones)


def distribution(counts, convention_error):
    errors = (F(3, 10), F(3, 10), F(1, 5), convention_error)
    mass = F(1)
    means = []
    for count, err in zip(counts, errors, strict=True):
        weight, p = history(count, err)
        mass *= weight
        means.append(p)
    return mass, tuple(means)


@lru_cache(maxsize=64)
def table(means, roles):
    """Compare two independent derivations including posterior probabilities."""
    tab = cove.exact(means, roles)
    check = cove._covariance(means, roles)
    if tab != check or cove.pick(tab) != cove._best(check):
        raise ArithmeticError("Exact and covariance calculations disagree")
    # A noisy convention check improves forced accuracy only if its
    # forecasts cross the threshold strictly. Ties do not justify a call.
    p0, p1 = tab[3][1:3]
    if (tab[3][3] > tab[4][3]) != (min(p0, p1) < HALF < max(p0, p1)):
        raise ArithmeticError("Decision-boundary check failed")
    return tuple(tab)


def score(row, truth):
    """Keep the policy's predictions fixed, but average over the true law."""
    z = truth[0]
    hits = loss = F(0)
    for mass, guess, p in zip((1 - z, z), row[1:3], truth[1:3], strict=True):
        hits += mass * (p if guess > HALF else 1 - p)
        loss += mass * ((1 - p) * guess**2 + p * (1 - guess) ** 2)
    return hits, loss


def assess(assumed, truth):
    """Evaluate all counterfactual actions. Only the selected one counts."""
    choice = cove.pick(assumed)
    best = cove.pick(truth)
    realized = [score(row, actual) for row, actual in zip(assumed, truth, strict=True)]
    accuracy, brier = realized[choice]
    optimum = truth[best][3]
    if accuracy > optimum or (accuracy == optimum and choice == 4 and best != 4):
        raise ArithmeticError("Exceeded the Bayes accuracy or tie-breaking call bound")
    if assumed == truth and any(
        pair != row[3:] for pair, row in zip(realized, truth, strict=True)
    ):
        raise ArithmeticError("True-law policy replay failed")
    assumed_best = max(assumed[i][3] for i in (0, 1, 2, 4))
    actual_best = max(realized[i][0] for i in (0, 1, 2, 4))
    metrics = {
        "accuracy": accuracy,
        "brier": brier,
        "calls": F(int(choice != 4)),
        "skipAccuracy": realized[4][0],
        "skipBrier": realized[4][1],
        "alwaysCAccuracy": realized[3][0],
        "alwaysCBrier": realized[3][1],
        "exclusiveC": F(int(assumed[3][3] > assumed_best)),
        "actualExclusiveC": F(int(realized[3][0] > actual_best)),
        "cBeatsSkip": F(int(assumed[3][3] > assumed[4][3])),
        "actualCBeatsSkip": F(int(realized[3][0] > realized[4][0])),
    }
    metrics.update({name: F(int(a == choice)) for a, name in enumerate(ACTIONS)})
    return metrics


def case(counts, signal, roles):
    """One past-count configuration with its true, within-signal mass."""
    mass, means = distribution(counts, SIGNALS[signal])
    truth = table(means, roles)
    policies = {"adaptive": assess(truth, truth)}
    for name, error in FIXED.items():
        _, belief = distribution(counts, error)
        policies[name] = assess(table(belief, roles), truth)
    return mass * ROLES[roles], policies


def _empty():
    return {name: defaultdict(F) for name in POLICIES}


def _add(totals, results, mass):
    for name, row in results.items():
        for metric, value in row.items():
            totals[name][metric] += mass * value


def summarize(totals, cases):
    policies = {}
    for name, tally in totals.items():
        row = dict(tally)
        actions = {a: row.pop(a) for a in ACTIONS}
        if (
            sum(actions.values()) != 1
            or row["calls"] != 1 - actions["skip"]
            or row["exclusiveC"] > actions["C"]
        ):
            raise ArithmeticError("Invalid weighted action rates")
        row["actions"] = actions
        policies[name] = row
    adaptive = policies["adaptive"]
    strict = {
        name: adaptive["accuracy"] > policies[name]["accuracy"]
        and adaptive["calls"] < policies[name]["calls"]
        for name in FIXED
    }
    return {
        "cases": cases,
        "policies": policies,
        "strictVs": strict,
        "strictVsAll": all(strict.values()),
    }


def run():
    strata = {s: _empty() for s in SIGNALS}
    masses = {s: F(0) for s in SIGNALS}
    count = 0
    for counts, roles, signal in product(product(range(4), repeat=4), ROLES, SIGNALS):
        mass, policies = case(counts, signal, roles)
        masses[signal] += mass
        _add(strata[signal], policies, mass)
        count += 1
    if count != 4096 or any(m != 1 for m in masses.values()):
        raise ArithmeticError("Incomplete REEF support")
    total = _empty()
    for rows in strata.values():
        _add(total, rows, F(1, 4))
    return {
        "cases": count,
        "exactCovarianceAgreement": True,
        "signalWeights": {s: F(1, 4) for s in SIGNALS},
        "overall": summarize(total, count),
        "bySignal": {s: summarize(rows, count // 4) for s, rows in strata.items()},
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, indent=2, sort_keys=True, allow_nan=False))
