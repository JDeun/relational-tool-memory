"""DOTTEREL. What can a pooled, paired audit say about a source probe?

The two commands and the finish are known. If changing source changes the
answer, relabel the answer as the natural source R. Conditional on each R,
a fraction w of audited events had this sensitivity. Matching S=R within
the sensitive and remaining strata has probabilities e and f respectively.
The strata may have different audit rates but not different rates for a
match and a mismatch within one stratum and R. This is a population model.

From h=w*e+(1-w)*f, eliminating 0<=f<=1 gives the sharp interval below.
Every interior point follows by mixing the two endpoint witnesses. A
fixed binary response rule has affine payoff in e, so endpoints suffice.
The only nonconstant maps follow S or invert S. Paying to return a
constant is dominated by skipping. The worst-case hit probabilities
for the nonconstant maps are lower and 1-upper. A positive guaranteed
gain needs one of these to exceed max(q,1-q)+COST. Randomization cannot
guarantee more: if the interval meets the skip-optimal region, that
point caps any policy at skip. Otherwise the closer endpoint caps any
policy at the value attained by the same nonconstant map throughout.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product

COST = Q(1, 64)
ACTIONS = ("skip", "follow", "invert")
RULES = {
    "skip": (0, 0),
    "skip1": (1, 1),
    "follow": (0, 1),
    "invert": (1, 0),
    "pay0": (0, 0),
    "pay1": (1, 1),
}


def bounds(w, h):
    if not (0 < w <= 1 and 0 <= h <= 1):
        raise ValueError("Need positive coverage and a valid match probability")
    w, h = Q(w), Q(h)
    return max(Q(0), (h + w - 1) / w), min(Q(1), h / w)


def witness(w, h, e):
    lo, hi = bounds(w, h)
    if not lo <= e <= hi:
        raise ValueError("Incompatible match probability")
    # With no remaining stratum f is arbitrary, choose zero.
    f = Q(0) if w == 1 else (Q(h) - w * e) / (1 - w)
    if not (0 <= f <= 1 and w * e + (1 - w) * f == h):
        raise ArithmeticError("Endpoint reconstruction failed")
    return f


def policy(q, lo, hi):
    if not (0 <= q <= 1 and 0 <= lo <= hi <= 1):
        raise ValueError("Invalid posterior or match interval")
    worst = dict(zip(ACTIONS, (max(q, 1 - q), lo - COST, 1 - hi - COST), strict=True))
    return max(ACTIONS, key=worst.get)


def enumerate_rules(q, e, answers=(0, 1)):
    """Payoffs from the four (R,S) masses and every binary response map."""
    mass = {
        (r, s): pr * (e if s == r else 1 - e)
        for r, pr in enumerate((1 - q, q))
        for s in range(2)
    }
    if sum(mass.values()) != 1 or min(mass.values()) < 0:
        raise ValueError("Invalid joint law")
    values = {}
    for name, rule in RULES.items():
        hit = sum((p for (r, s), p in mass.items() if answers[r] == rule[s]), Q())
        values[name] = hit - (0 if name.startswith("skip") else COST)
    # "skip" is the better constant. Preserve the original tie ordering.
    values["skip"] = max(values.pop("skip1"), values["skip"])
    return values


def check(q, w, h):
    lo, hi = bounds(w, h)
    naive, safe = policy(q, h, h), policy(q, lo, hi)
    assumed = enumerate_rules(q, h)
    if naive != max(assumed, key=assumed.get):
        raise ArithmeticError("Incorrect plug-in decision")
    worlds = []
    for e in (lo, hi):
        values = enumerate_rules(q, e)
        oracle = policy(q, e, e)
        if oracle != max(values, key=values.get) or tuple(
            values[k] for k in ACTIONS
        ) != (max(q, 1 - q), e - COST, 1 - e - COST):
            raise ArithmeticError("Endpoint rule mismatch")
        for answer in (0, 1):
            fixed = enumerate_rules(q, e, (answer, answer))
            if fixed["skip"] != 1 or any(
                v >= 1 for k, v in fixed.items() if k != "skip"
            ):
                raise ArithmeticError("A constant finish should skip")
        worlds.append(
            {"e": e, "f": witness(w, h, e), "oracle": oracle, "utility": values}
        )
    minima = {k: min(t["utility"][k] for t in worlds) for k in worlds[0]["utility"]}
    if safe != max(minima, key=minima.get):
        raise ArithmeticError("Worst-case decision mismatch")
    return {"q": q, "w": w, "h": h, "naive": naive, "maximin": safe, "worlds": worlds}


def summary(rows, name):
    counts = Counter(
        settings=0,
        anyCall=0,
        bothCall=0,
        possibleLoss=0,
        anyMissedGain=0,
        anySkippedGain=0,
        endpointCalls=0,
        endpointLosses=0,
        endpointMissedGains=0,
        endpointSkippedGains=0,
        endpointOracleGains=0,
    )
    total = Q()
    for row in rows:
        counts["settings"] += 1
        calls = losses = missed = skipped = 0
        for world in row["worlds"]:
            key = world["oracle"] if name == "oracle" else row[name]
            values = world["utility"]
            value = values[key]
            total += value
            calls += key != "skip"
            losses += value < values["skip"]
            gain = values[world["oracle"]] > values["skip"]
            counts["endpointOracleGains"] += gain
            missed += gain and value < values[world["oracle"]]
            skipped += gain and key == "skip"
        counts["anyCall"] += calls > 0
        counts["bothCall"] += calls == 2
        counts["possibleLoss"] += losses > 0
        counts["anyMissedGain"] += missed > 0
        counts["anySkippedGain"] += skipped > 0
        counts["endpointCalls"] += calls
        counts["endpointLosses"] += losses
        counts["endpointMissedGains"] += missed
        counts["endpointSkippedGains"] += skipped
    return {**counts, "meanEndpointUtility": total / (2 * len(rows))}


def biased():
    """All audited cases are sensitive but sampling depends on agreement."""
    worlds = []
    for e, match, mismatch in ((Q(1, 4), Q(1), Q(1, 3)), (Q(3, 4), Q(1, 3), Q(1))):
        rate = e * match + (1 - e) * mismatch
        worlds.append(
            {
                "w": Q(1),
                "q": Q(1, 2),
                "e": e,
                "sampleGivenMatch": match,
                "sampleGivenMismatch": mismatch,
                "sampleRate": rate,
                "h": e * match / rate,
                "oracle": policy(Q(1, 2), e, e),
            }
        )
    return worlds


def study():
    rows = [
        check(Q(i, 4), Q(j, 4), Q(k, 8))
        for i, j, k in product(range(1, 4), range(1, 5), range(9))
    ]
    return {
        "cost": COST,
        "note": "One setting has two endpoint slots, even when they coincide. Loss and gain use net utility versus skipping. Missed gains include wrong direction. Skipped gains require no call. Equal weighting of endpoint slots is descriptive.",
        "summary": {
            name: summary(rows, name) for name in ("naive", "maximin", "oracle")
        },
        "example": check(Q(1, 2), Q(1, 4), Q(3, 4)),
        "selectionBias": biased(),
        "settings": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, indent=2, sort_keys=True))
