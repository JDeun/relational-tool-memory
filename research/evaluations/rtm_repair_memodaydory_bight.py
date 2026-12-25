"""BIGHT. Exact population call budgets under the REEF synthetic law.

A boundary coin is independent of every potential observation. All conditions
with equal expected accuracy gain share the same inclusion probability.
The objective is accuracy. Brier is reported, not optimized across ties.
There is no claim about estimated posteriors or measured inference costs.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

if __package__:
    from . import rtm_repair_memodaydory_reef as reef
else:
    import rtm_repair_memodaydory_reef as reef


CAPS = (F(0), F(1, 4), F(1, 2), F(3, 4), F(1))
THRESHOLDS = (F(1, 100), F(1, 50), F(1, 20), F(1, 10))


@dataclass(frozen=True)
class Entry:
    """An observable history and its best optional action before the new draw."""

    signal: str
    mass: F
    action: str
    gain: F
    skip_accuracy: F
    skip_brier: F
    brier: F


def population():
    totals = reef._empty()
    entries = []
    for counts, roles, signal in product(
        product(range(4), repeat=4), reef.ROLES, reef.SIGNALS
    ):
        weight, policies = reef.case(counts, signal, roles)
        weight /= len(reef.SIGNALS)
        reef._add(totals, policies, weight)
        row = policies["adaptive"]
        # REEF maximizes forced accuracy, preferring skip in a tie, then the
        # lowest Brier and earlier action. A zero gain therefore never calls.
        (action,) = (a for a in reef.ACTIONS if row[a] == 1)
        gain = row["accuracy"] - row["skipAccuracy"]
        if not 0 <= gain <= 1 or (gain == 0) != (action == "skip"):
            raise ArithmeticError("Non-optimal optional action")
        entries.append(
            Entry(
                signal,
                weight,
                action,
                gain,
                row["skipAccuracy"],
                row["skipBrier"],
                row["brier"],
            )
        )
    if len(entries) != 4096 or any(
        sum(x.mass for x in entries if x.signal == s) != F(1, 4) for s in reef.SIGNALS
    ):
        raise ArithmeticError("Missing signal stratum")
    return entries, reef.summarize(totals, len(entries))["policies"]


def histogram(entries):
    mass = defaultdict(F)
    for row in entries:
        if row.gain > 0:
            mass[row.gain] += row.mass
    return dict(sorted(mass.items(), reverse=True))


def boundary(mass, cap):
    """Last occupied gain and common probability on that gain level."""
    if type(cap) is not F or not 0 <= cap <= 1:
        raise ValueError("Expected an exact probability budget")
    left = cap
    for gain in sorted(mass, reverse=True):
        if left <= mass[gain]:
            return gain, left / mass[gain]
        left -= mass[gain]
    # Spare capacity never forces a zero-value call.
    return F(0), F(0)


def dual(mass, cap, cut):
    """Evaluate at the chosen multiplier and minimize independently.

    The piecewise linear dual has slope cap minus remaining mass between
    consecutive breakpoints. The last segment has nonnegative slope.
    """
    value = cut * cap + sum(p * max(F(0), g - cut) for g, p in mass.items())
    current = sum((p * g for g, p in mass.items()), F(0))
    minimum = current
    remaining = sum(mass.values(), F(0))
    previous = F(0)
    for g in sorted(mass):
        current += (g - previous) * (cap - remaining)
        minimum = min(current, minimum)
        remaining -= mass[g]
        previous = g
    if remaining or minimum != value:
        raise ArithmeticError("Boundary is not a minimizing multiplier")
    return minimum


def _rates(rows, cut, fraction):
    actions = dict.fromkeys(reef.ACTIONS, F(0))
    losses = dict.fromkeys(reef.ACTIONS, F(0))
    mass = correct = increase = F(0)
    for x in rows:
        prob = fraction if x.gain == cut else F(int(x.gain > cut))
        if x.gain == 0:
            prob = F(0)
        called = x.mass * prob
        skipped = x.mass - called
        actions[x.action] += called
        actions["skip"] += skipped
        losses[x.action] += called * x.brier
        losses["skip"] += skipped * x.skip_brier
        mass += x.mass
        correct += x.mass * x.skip_accuracy
        increase += called * x.gain
    if not mass or sum(actions.values()) != mass:
        raise ArithmeticError("Missing action mass")
    return {
        "accuracy": (correct + increase) / mass,
        "gain": increase / mass,
        "calls": 1 - actions["skip"] / mass,
        "brier": sum(losses.values()) / mass,
        "actions": {a: p / mass for a, p in actions.items()},
        "actionBrier": {a: losses[a] / p if p else None for a, p in actions.items()},
    }


def evaluate(entries, baselines, cut, fraction):
    if not 0 <= fraction <= 1 or cut < 0:
        raise ValueError("Invalid admission rule")
    result = _rates(entries, cut, fraction)
    strata = defaultdict(list)
    for row in entries:
        strata[row.signal].append(row)
    comparisons = {
        name: result["accuracy"] > ref["accuracy"] and result["calls"] < ref["calls"]
        for name, ref in baselines.items()
    }
    return {
        **result,
        "boundaryG": cut,
        "boundaryFraction": fraction,
        "bySignal": {s: _rates(rows, cut, fraction) for s, rows in strata.items()},
        "strictVs": comparisons,
        "strictVsAll": all(comparisons.values()),
    }


def budget(entries, mass, baselines, cap):
    cut, fraction = boundary(mass, cap)
    optimal = evaluate(entries, baselines, cut, fraction)
    conservative = evaluate(entries, baselines, cut, F(int(fraction == 1)))
    bound = dual(mass, cap, cut)
    if (
        optimal["gain"] != bound
        or optimal["calls"] != min(cap, sum(mass.values(), F(0)))
        or conservative["calls"] > optimal["calls"]
        or conservative["gain"] > bound
    ):
        raise ArithmeticError("Budget or optimality failure")
    return {
        "cap": cap,
        "dualGain": bound,
        "dualExact": True,
        "optimal": optimal,
        "conservative": conservative,
    }


def dominance(entries, mass, baselines):
    """Existence among arbitrary randomized policies on this finite law.

    Any joint strict winner must exceed the largest fixed accuracy at less
    than the smallest fixed call rate c. Conversely, if F(c) clears that
    threshold, the accuracy frontier is 1-Lipschitz since gains are ≤ 1.
    Shrinking c by less than the gap gives a strict witness if c > 0.
    """
    c = min(x["calls"] for x in baselines.values())
    threshold = max(x["accuracy"] for x in baselines.values())
    best = budget(entries, mass, baselines, c)["optimal"]
    gap = best["accuracy"] - threshold
    possible = c > 0 and gap > 0
    cap = witness = None
    if possible:
        cap = c - min(c, gap) / 2
        witness = budget(entries, mass, baselines, cap)["optimal"]
        if not witness["strictVsAll"]:
            raise ArithmeticError("Missing strict witness")
    return {
        "minFixedCalls": c,
        "maxFixedAccuracy": threshold,
        "bestAtMinFixedCalls": best["accuracy"],
        "accuracyGap": gap,
        "possible": possible,
        "witnessCap": cap,
        "witness": witness,
    }


def run():
    entries, all_policies = population()
    fixed = {name: all_policies[name] for name in reef.FIXED}
    mass = histogram(entries)
    budgets = {str(cap): budget(entries, mass, fixed, cap) for cap in CAPS}
    for field in ("accuracy", "brier", "calls", "actions"):
        if budgets["1"]["optimal"][field] != all_policies["adaptive"][field]:
            raise ArithmeticError("Unrestricted policy must match REEF")
    return {
        "cases": len(entries),
        "positiveMass": sum(mass.values(), F(0)),
        "gainMass": [{"gain": g, "mass": p} for g, p in mass.items()],
        "fixed": fixed,
        "caps": budgets,
        "thresholds": {str(x): evaluate(entries, fixed, x, F(0)) for x in THRESHOLDS},
        "jointDominance": dominance(entries, mass, fixed),
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True, indent=2, allow_nan=False))
