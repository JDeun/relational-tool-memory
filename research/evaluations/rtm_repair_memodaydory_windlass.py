"""WINDLASS. Distinguish uncertainty about error rate and about dependence.

A calibration history comes from one old type. The type may change while
the rate persists. In the new environment the optional probe is an error
pair from another event. It shares the two latent parameters, not the errors
of the event being predicted. Decisions use unnormalized integer masses.
"""

import json
from collections import Counter
from fractions import Fraction as F
from functools import cache
from math import comb
from typing import NamedTuple

P = (F(1, 4), F(1, 3))
Q = (F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(7, 8), F(1))
SIZES = (0, 1, 4, 16)
COST = F(1, 200)
RULES = (
    "joint",
    "product",
    "meanP",
    "fixedQuarter",
    "fixedThird",
    "trust",
    "ignore",
    "knownP",
)
MODES = ("never", "selective", "always")
FIELDS = (
    "orAccuracy",
    "xorAccuracy",
    "probe",
    "fixed",
    "lost",
    "orDifference",
    "probeDifference",
)

# Rows are (quarter independent, quarter copied, third independent, third
# copied). Columns are 00, 01, 10, 11 in units of 1/144.
D = 144
LAWS = ((81, 27, 27, 9), (108, 0, 0, 36), (64, 32, 32, 16), (96, 0, 0, 48))


def histories(n):
    """Aggregate the two symmetric disagreements, retaining their count."""
    for m in range(n + 1):
        for h in range(n - m + 1):
            z = n - m - h
            multiplicity = comb(n, m) * comb(n - m, h)
            yield (
                (z, m, h),
                tuple(multiplicity * a**z * (b + c) ** m * d**h for a, b, c, d in LAWS),
            )


def transition(old, q):
    """Shift the type inside each rate stratum. Prior on old states is uniform."""
    a, b = q.numerator, q.denominator - q.numerator
    l, h, u, v = old
    return a * l + b * h, b * l + a * h, a * u + b * v, b * u + a * v


def product_weights(joint):
    a, b, c, d = joint
    return ((a + b) * (a + c), (a + b) * (b + d), (c + d) * (a + c), (c + d) * (b + d))


def mean_laws(joint):
    """Fix the rate at its posterior mean. Only the type remains uncertain."""
    a, b, c, d = joint
    y = 3 * (a + b) + 4 * (c + d)
    scale = 12 * sum(joint)
    x = scale - y
    return (a + c, b + d), ((x * x, x * y, x * y, y * y), (x * scale, 0, 0, y * scale))


class Plan(NamedTuple):
    before: int
    after: tuple[int, int, int, int]
    ask: bool


def decision(weights, laws=LAWS):
    """Plan for current observation 00 by jointly updating all hidden states.

    Uniform latent bits imply the observation is uninformative about the
    hidden state. For every supported rate, P(error 00 or 11)>1/2 so XOR
    equals the observed parity. All other error cells are strictly below
    1/2, hence OR is always 1 away from observation 00, even after probing.
    """
    scale = sum(laws[0])
    differences = [0] * 4
    for weight, row in zip(weights, laws, strict=True):
        if (
            sum(row) != scale
            or 2 * (row[0] + row[3]) <= scale
            or 2 * max(row[1:]) >= scale
        ):
            raise ValueError("Unsupported probability table")
        # Joint mass difference P(OR=0,Z=z)-P(OR=1,Z=z) at observation 00.
        signed = weight * (2 * row[0] - scale)
        for z, v in enumerate(row):
            differences[z] += signed * v
    before = sum(differences)
    improvement = sum(max(0, v) for v in differences) - max(0, before)
    gain = F(improvement, sum(weights) * scale**2)
    plan = Plan(int(before <= 0), tuple(int(d <= 0) for d in differences), gain > COST)
    return plan, gain


def policies(old, q):
    new = transition(old, q)
    plans = {
        "joint": decision(new)[0],
        "product": decision(product_weights(new))[0],
        "meanP": decision(*mean_laws(new))[0],
        "fixedQuarter": decision(new[:2], LAWS[:2])[0],
        "fixedThird": decision(new[2:], LAWS[2:])[0],
        "trust": decision(old)[0],
        "ignore": decision(transition(old, F(1, 2)))[0],
    }
    return new, plans


def _actions(plan, mode):
    """Number of equally likely observations requesting a probe, and OR at 00."""
    if mode == "always":
        return 4, plan.after
    if mode == "selective" and plan.ask:
        return 1, plan.after
    return 0, (plan.before,) * 4


@cache
def _score(t, plan, reference, mode):
    """Integer masses over four observations, current errors and probe errors."""
    truth = LAWS[t]
    calls, answers = _actions(plan, mode)
    baseline, ref = _actions(reference, mode)
    zeros = sum(m for m, a in zip(truth, answers, strict=True) if not a)
    mismatch = sum(m for m, a, b in zip(truth, answers, ref, strict=True) if a != b)
    # Always answering OR=1 is right on three quarters of latent inputs.
    hits = 3 * D * D + zeros * (2 * truth[0] - D)
    changed = zeros if plan.before else D - zeros
    fixed = changed * (truth[0] if plan.before else D - truth[0])
    lost = changed * D - fixed
    pre = 3 * D * D + (1 - plan.before) * D * (2 * truth[0] - D)
    if hits != pre + fixed - lost:
        raise ArithmeticError("Unpaired corrections")
    return (
        hits,
        4 * D * (truth[0] + truth[3]),
        calls * D * D,
        fixed,
        lost,
        mismatch * D,
        abs(calls - baseline) * D * D,
    )


def _metrics(counts, denom, mode):
    sums = [0] * len(FIELDS)
    for (t, plan, ref), mass in counts.items():
        for i, v in enumerate(_score(t, plan, ref, mode)):
            sums[i] += mass * v
    row = {
        key: F(val, denom * 4 * D * D) for key, val in zip(FIELDS, sums, strict=True)
    }
    row["net"] = row["orAccuracy"] - COST * row["probe"]
    return row


def _world(group, denominator):
    if any(sum(counts.values()) != denominator for counts in group.values()):
        raise ArithmeticError("History masses must sum to one")
    scores = {
        rule: {mode: _metrics(counts, denominator, mode) for mode in MODES}
        for rule, counts in group.items()
    }
    best = scores["knownP"]["selective"]["net"]
    if any(item["net"] > best for arm in scores.values() for item in arm.values()):
        raise ArithmeticError("Exceeded the rate-informed optimum")
    return scores


def study(q, n):
    groups = [{rule: Counter() for rule in RULES} for _ in P]
    for _, old in histories(n):
        masses, plans = policies(old, q)
        for t, mass in enumerate(masses):
            if mass:
                group = groups[t // 2]
                known = plans[("fixedQuarter", "fixedThird")[t // 2]]
                for rule, counts in group.items():
                    chosen = known if rule == "knownP" else plans[rule]
                    counts[t, chosen, plans["joint"]] += mass
    denominator = 2 * D**n * q.denominator
    worlds = {
        str(p): _world(group, denominator) for p, group in zip(P, groups, strict=True)
    }
    mean = {
        rule: {
            mode: {
                metric: sum(w[rule][mode][metric] for w in worlds.values()) / 2
                for metric in (*FIELDS, "net")
            }
            for mode in MODES
        }
        for rule in RULES
    }
    optimum = mean["joint"]["selective"]["net"]
    if any(
        item["net"] > optimum
        for name, arm in mean.items()
        if name != "knownP"
        for item in arm.values()
    ):
        raise ArithmeticError("Exceeded the Bayesian optimum under the prior")
    gaps = {
        name: rows["joint"]["selective"]["net"] - rows["meanP"]["selective"]["net"]
        for name, rows in {**worlds, "priorMean": mean}.items()
    }
    return {
        "byP": worlds,
        "priorMean": mean,
        "jointMinusMeanP": gaps,
        "winsBothRates": all(gaps[str(p)] > 0 for p in P),
    }


def counterexample():
    old = next(weights for counts, weights in histories(1) if counts == (0, 1, 0))
    new, plans = policies(old, F(1))
    _, gain = decision(new)
    posterior = F(sum(new[:2]), sum(new))
    if posterior != F(27, 59) or gain != F(3299, 611712) or not plans["joint"].ask:
        raise ArithmeticError("Uncertain-rate example not reproduced")
    if any(plans[key].ask for key in ("fixedQuarter", "fixedThird", "meanP")):
        raise ArithmeticError("A known independent type with fixed rate cannot learn")
    return {
        "pQuarter": str(posterior),
        "pThird": str(1 - posterior),
        "grossGain": str(gain),
        "netGain": str(gain - COST),
        "orBefore": plans["joint"].before,
        "orAfterByProbe": plans["joint"].after,
        "askAt00": {name: plan.ask for name, plan in plans.items()},
    }


def _public(data):
    if isinstance(data, F):
        return float(data)
    if isinstance(data, dict):
        return {k: _public(v) for k, v in data.items()}
    return data


def report():
    grid = {str(q): {str(n): study(q, n) for n in SIZES} for q in Q}
    increases = []
    strict = []
    wins_both = []
    for q, rows in grid.items():
        for n, row in rows.items():
            if row["jointMinusMeanP"]["priorMean"] > 0:
                strict.append([q, int(n)])
                if row["winsBothRates"]:
                    wins_both.append([q, int(n)])
        for label in ("priorMean", "1/4", "1/3"):
            prev = None
            for n, row in rows.items():
                source = row["priorMean"] if label == "priorMean" else row["byP"][label]
                item = source["joint"]["selective"]
                if prev is not None:
                    if item["probe"] > prev["probe"]:
                        increases.append([q, label, int(n)])
                    if label == "priorMean" and item["net"] < prev["net"]:
                        raise ArithmeticError(
                            "More prior information decreased expected value"
                        )
                prev = item
    return _public(
        {
            "counterexample": counterexample(),
            "byTransition": grid,
            "cost": str(COST),
            "jointStrictVsMeanP": strict,
            "alsoStrictAtBothRates": wins_both,
            "probeIncreasesAt": increases,
            "probeNonincreasingOnPrior": not any(
                row[1] == "priorMean" for row in increases
            ),
        }
    )


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
