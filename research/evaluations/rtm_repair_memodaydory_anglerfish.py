"""ANGLERFISH. Price information about sharing before observing a stream of tools."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb
from typing import NamedTuple

import rtm_repair_memodaydory_pikeperch as p

STAY = Q(7, 8)
FEE = Q(1, 8)
METHODS = ("s", "two", "xor")
SIZES = (0, 1, 2, 4, 8, 16, 32)
HORIZONS = (1, 16, 256)
SCENARIOS = ("stay", "change", "mixture")


def positive(lam, method):
    # A positive calibration result is a reported 1, or disagreement
    # between the two separate noisy bit reports for method two.
    if method == "s":
        truth = Q(1, 4)
        error = Q(1, 8)
    elif method in ("two", "xor"):
        truth = (1 - lam) * Q(3, 8)
        error = Q(7, 32) if method == "two" else Q(1, 8)
    else:
        raise ValueError("invalid calibration scheme")
    return error + (1 - 2 * error) * truth


def explicit_positive(lam, method):
    """Check the channel formula by enumerating noisy replies on one tool."""
    weights = p.prior(lam)
    if method == "two":
        yes = sum(sum(p.observe(p.observe(weights, 0, b), 1, 1 - b)) for b in (0, 1))
        return Q(yes, 64 * sum(weights))
    return Q(sum(p.observe(weights, 0 if method == "s" else 3, 1)), 8 * sum(weights))


def binomial(n, k, rate):
    return comb(n, k) * rate**k * (1 - rate) ** (n - k)


def update(old, stay_likelihood, change_likelihood):
    # Environment is shared across calibration tools. Mix the two
    # likelihoods of the whole count, never the per-observation rates.
    mass = STAY * stay_likelihood + (1 - STAY) * change_likelihood
    keep = STAY * stay_likelihood / mass
    return keep, keep * old + (1 - keep) * (1 - old)


@cache
def policy(lam):
    # The single-tool prior is affine in lambda. Optimize once on the
    # posterior predictive mixture, not on a sampled or MAP environment.
    return p.solve(p.prior(lam), 4, FEE)


class Entry(NamedTuple):
    method: str
    m: int
    calls: int
    stay: Q
    change: Q
    mixture: Q

    def total(self, scenario, horizon):
        return horizon * getattr(self, scenario) - self.calls * FEE


def calibration(old, method, m):
    rates = tuple(positive(lam, method) for lam in (old, 1 - old))
    if any(
        rate != explicit_positive(lam, method)
        for rate, lam in zip(rates, (old, 1 - old), strict=True)
    ):
        raise ArithmeticError("calibration law mismatch")
    mass = [Q(), Q()]
    total = [Q(), Q()]
    weighted = Q()
    for k in range(m + 1):
        likelihoods = tuple(binomial(m, k, rate) for rate in rates)
        keep, lam = update(old, *likelihoods)
        if method == "s" and keep != STAY:
            raise ArithmeticError("marginal-only evidence shifted the prior")
        plan = policy(lam)
        for i, actual in enumerate((old, 1 - old)):
            mass[i] += likelihoods[i]
            total[i] += likelihoods[i] * p.evaluate(plan, p.prior(actual)).net(FEE)
        # Independent predictive-prior check of the 7:1 weighted utility.
        marginal = STAY * likelihoods[0] + (1 - STAY) * likelihoods[1]
        weighted += marginal * p.evaluate(plan, p.prior(lam)).net(FEE)
    if mass != [1, 1] or weighted != STAY * total[0] + (1 - STAY) * total[1]:
        raise ArithmeticError("calibration weights do not reconcile")
    return Entry(method, m, m * (2 if method == "two" else 1), *total, weighted)


def optimal(rows, scenario, horizon):
    return min(
        rows,
        key=lambda r: (
            -r.total(scenario, horizon),
            r.calls,
            r.m,
            METHODS.index(r.method),
        ),
    )


def describe(row, baseline, horizon):
    gross = {k: row.total(k, horizon) for k in SCENARIOS}
    return {
        "method": row.method,
        "m": row.m,
        "calibration_calls": row.calls,
        "net": {k: str(v) for k, v in gross.items()},
        "vs_no_calibration": {
            k: str(v - baseline.total(k, horizon)) for k, v in gross.items()
        },
    }


def comparison(rows, horizon):
    base = next(r for r in rows if r.m == 0)
    choice = optimal(rows, "mixture", horizon)
    return {
        "tools": horizon,
        "prior_choice": describe(choice, base, horizon),
        "retrospective_only": {
            name: describe(optimal(rows, name, horizon), base, horizon)
            for name in ("stay", "change")
        },
        "net_by_index": [
            [str(row.total(s, horizon)) for s in SCENARIOS] for row in rows
        ],
        "paid_loss_indices": {
            s: [
                i
                for i, r in enumerate(rows)
                if r.calls and r.total(s, horizon) < base.total(s, horizon)
            ]
            for s in SCENARIOS
        },
    }


def study(old):
    rows = [calibration(old, method, m) for method, m in product(METHODS, SIZES)]
    if any(r[3:] != rows[0][3:] for r in rows if r.method == "s" or r.m == 0):
        raise ArithmeticError("uninformative calibration had predictive value")
    return {
        "positive_rates": {
            method: [str(positive(lam, method)) for lam in (old, 1 - old)]
            for method in METHODS
        },
        "by_index": [
            {
                "method": r.method,
                "m": r.m,
                "calibration_calls": r.calls,
                "net_per_tool_before_calibration": [
                    str(getattr(r, s)) for s in SCENARIOS
                ],
            }
            for r in rows
        ],
        "horizons": [comparison(rows, h) for h in HORIZONS],
    }


def audit():
    return {
        "prior_stay": str(STAY),
        "cost_per_check": str(FEE),
        "scenario_order": SCENARIOS,
        "by_old_lambda": {str(old): study(old) for old in p.RATES},
        "note": "Indices start at zero. Positive rates are ordered stay,change. One calibrated prior is reused without updating across subsequent tools. Only prior_choice is chosen before the true regime is revealed.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
