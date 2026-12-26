"""CAPRAIL. Exact transfer decisions from separate tool histories and probes."""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product
from typing import NamedTuple

RATES = (F(1, 4), F(3, 4))
COST = F(1, 24)
LAWS = tuple(tuple(F(i, 3) for i in row) for row in ((1, 1, 1, 0), (2, 0, 0, 1)))
PRODUCT = tuple(F(i, 9) for i in (4, 2, 2, 1))
POLICIES = (
    "selective",
    "never",
    "always00",
    "ignore",
    "ignoreNever",
    "trust",
    "independent",
    "oracle",
    "oracleNever",
)
METRICS = ("before", "accuracy", "probeRate", "fixed", "lost", "net")


class Decision(NamedTuple):
    before: bool
    probe: bool
    after: tuple[bool, ...]


def likelihood(rho, history):
    """Probability of this particular ordered string of matches."""
    m = sum(history)
    return rho**m * (1 - rho) ** (len(history) - m)


def transfer(history):
    evidence = [likelihood(r, history) for r in RATES]
    return sum(r * p for r, p in zip(RATES, evidence, strict=True)) / sum(evidence)


@cache
def value(z, y):
    """Return prior decision, value of information, and actions for probe 00..11.

    Under uniform true inputs, the observed pair does not update the law.
    A negative OR requires error == observed. The probe's error is from an
    independent event with the same law, never a label for this request.
    """
    low, high = LAWS
    negative = (1 - z) * low[y] + z * high[y]
    before = negative <= F(1, 2)
    after = []
    best = F(0)
    for a, b in zip(low, high, strict=True):
        mass = (1 - z) * a + z * b
        no = (1 - z) * a * low[y] + z * b * high[y]
        yes = mass - no
        after.append(yes >= no if mass else before)
        best += max(yes, no)
    return before, best - max(negative, 1 - negative), tuple(after)


def decide(policy, source, y, history, known_rate=None, cost=COST):
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    if (policy in ("oracle", "oracleNever")) != (known_rate in RATES) or (
        policy not in ("oracle", "oracleNever") and known_rate is not None
    ):
        raise ValueError("Only the oracle policies receive the true transfer rate")
    if policy == "independent":
        answer = PRODUCT[y] <= F(1, 2)
        return Decision(answer, False, (answer,) * 4)
    if policy in ("ignore", "ignoreNever"):
        z = F(1, 2)
    elif policy == "trust":
        z = F(source)
    else:
        rate = transfer(history) if known_rate is None else known_rate
        z = rate if source else 1 - rate
    before, gain, after = value(z, y)
    probe = gain > cost
    if policy == "always00":
        probe = y == 0
    elif policy in ("never", "ignoreNever", "oracleNever"):
        probe = False
    return Decision(before, probe, after if probe else (before,) * 4)


def events(rho, history, source):
    """Enumerate true input, law transfer, both request errors and probe errors."""
    # One factor 1/2 for the source law, one 1/4 for the uniform truth pair.
    base = likelihood(rho, history) / 8
    for target, truth, error, aux in product(range(2), range(4), range(4), range(4)):
        law = LAWS[target]
        prob = base * (rho if target == source else 1 - rho) * law[error] * law[aux]
        if prob:
            yield truth ^ error, aux, bool(truth), prob


def evaluate(rho, n):
    totals = {name: dict.fromkeys(METRICS, F(0)) for name in POLICIES}
    mass = F(0)
    for history in product((0, 1), repeat=n):
        for source in (0, 1):
            plans = [
                {
                    name: decide(
                        name,
                        source,
                        y,
                        history,
                        rho if name in ("oracle", "oracleNever") else None,
                    )
                    for name in POLICIES
                }
                for y in range(4)
            ]
            for y, aux, target, p in events(rho, history, source):
                mass += p
                for name, d in plans[y].items():
                    pre = d.before == target
                    post = d.after[aux] == target
                    row = totals[name]
                    if pre:
                        row["before"] += p
                    if post:
                        row["accuracy"] += p
                    if d.probe:
                        row["probeRate"] += p
                    if pre != post:
                        row["fixed" if post else "lost"] += p
    if mass != 1:
        raise ArithmeticError("Incomplete event law")
    for row in totals.values():
        row["net"] = row["accuracy"] - COST * row["probeRate"]
        if (
            row["before"] + row["fixed"] - row["lost"] != row["accuracy"]
            or row["fixed"] + row["lost"] > row["probeRate"]
        ):
            raise ArithmeticError("Inconsistent changes")
    return totals


def panel(n):
    cases = {str(r): evaluate(r, n) for r in RATES}
    prior = {
        name: {k: sum(t[name][k] for t in cases.values()) / 2 for k in METRICS}
        for name in POLICIES
    }
    for name, row in prior.items():
        ceiling = prior["oracle" if name.startswith("oracle") else "selective"]["net"]
        if row["net"] > ceiling or ceiling > prior["oracle"]["net"]:
            raise ArithmeticError("Bayes policy dominated under its prior")
    return {**cases, "prior": prior}


def verify_gain(z):
    """Closed form independent of the joint event enumeration."""
    expected = (
        z / 9 if z <= F(1, 3) else (4 * z - 1) / 9 if z <= F(1, 2) else 2 * (1 - z) / 9
    )
    gains = [value(z, y)[1] for y in range(4)]
    if gains != [expected, 0, 0, 0]:
        raise ArithmeticError("Probe gain disagrees with analytic result")
    return expected


def interval(data):
    # Find the adjacent decision thresholds of the adaptive policies.
    gains = set()
    for n in range(3):
        for h in product((0, 1), repeat=n):
            z = transfer(h)
            gains.update((verify_gain(z), verify_gain(1 - z)))
    if COST in gains:
        raise ArithmeticError("Reference probe cost is a tie")
    lower = max(x for x in gains if x < COST)
    upper = min(x for x in gains if x > COST)
    if (lower, upper) != (F(1, 30), F(1, 18)):
        raise ArithmeticError("Unexpected decision thresholds")
    # On the entire open interval the plans are constant. Utility is affine.
    diffs = {}
    for k in data["0"]:
        a, b, c = (data[str(n)][k]["selective"] for n in range(3))
        intercept = c["accuracy"] - a["accuracy"]
        slope = a["probeRate"] - c["probeRate"]
        ends = [intercept + slope * v for v in (lower, upper)]
        diffs[k] = {
            "firstNetUnchanged": all(a[m] == b[m] for m in ("accuracy", "probeRate")),
            "accuracyChange": intercept,
            "probeReduction": slope,
            "netChangeLimits": ends,
            "tradeoffThroughout": intercept < 0 < slope and min(ends) > 0,
        }
    return {
        "lowerExclusive": lower,
        "upperExclusive": upper,
        "gainsAt00": sorted(gains),
        "relativeToZero": diffs,
    }


def report():
    data = {str(n): panel(n) for n in range(3)}
    prior = [data[str(n)]["prior"] for n in range(3)]
    a, b, c = (p["selective"] for p in prior)
    return {
        "cost": COST,
        "byHistory": data,
        "costInterval": interval(data),
        "priorHypothesis": {
            "firstImprovesWithoutProbe": prior[1]["never"]["accuracy"]
            > prior[0]["never"]["accuracy"],
            "firstNetUnchanged": a["net"] == b["net"],
            "secondTradesAccuracyForNet": (
                c["accuracy"] < b["accuracy"]
                and c["probeRate"] < b["probeRate"]
                and c["net"] > b["net"]
            ),
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), default=str, indent=2, sort_keys=True))
