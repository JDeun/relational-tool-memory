"""PTARMIGAN. Known symmetric marginal errors, unknown dependence."""

import json
from fractions import Fraction as Q
from itertools import combinations, product

RATES = (1, 4, 6, 8, 10, 12, 15)
RULES = ("skip0", "skip1", "read00", "read01", "read10", "read11")


def scores(d, e, h, c, x):
    """Condition on report B. Error overlap x is in 256ths."""
    lo, hi = max(0, e + h - 16) * 16, min(e, h) * 16
    if not lo <= x <= hi:
        raise ValueError("infeasible overlap")
    a = ((8 - d) * (16 * e - x), (8 - d) * x)
    b = (d * (16 * h - x), d * (256 - 16 * e - 16 * h + x))
    mass = sum(a) + sum(b)
    if mass != 16 * ((8 - d) * e + d * (16 - e)):
        raise ArithmeticError("edit likelihood depends on overlap")
    return (
        Q(sum(a), mass),
        Q(sum(b), mass),
        *(
            Q((a, b)[i][0] + (a, b)[j][1], mass) - Q(c, 64)
            for i, j in product((0, 1), repeat=2)
        ),
    )


def best(values):
    return max(range(len(values)), key=values.__getitem__)


def blend(values, i, j, p):
    return p * values[i] + (1 - p) * values[j]


def robust(low, high):
    """Worst case occurs at an endpoint. A frontier edge needs at most two rules."""
    floors = [min(x, y) for x, y in zip(low, high, strict=True)]
    single = best(floors)
    winner = (single, single, Q(1))
    guarantee = floors[single]
    for i, j in combinations(range(len(low)), 2):
        u = low[i] - high[i]
        v = low[j] - high[j]
        if u * v >= 0:
            continue
        p = Q(v, v - u)
        value = blend(low, i, j, p)
        if value != blend(high, i, j, p):
            raise ArithmeticError("unequal intersection")
        if value > guarantee:
            winner = (i, j, p)
            guarantee = value
    return single, winner, guarantee


def evaluate(d, e, h, c):
    lo, hi = max(0, e + h - 16) * 16, min(e, h) * 16
    points = (lo, hi, e * h, (lo + hi) // 2)
    values = [scores(d, e, h, c, x) for x in points]
    low, high, ind, _ = values
    assume = best(ind)
    skip = best(ind[:2])
    single, mix, floor = robust(low, high)
    safe = min(low[single], high[single])
    for v in values[2:]:
        if v[single] < safe or blend(v, *mix) < floor:
            raise ArithmeticError("lower bound violated")
    rows = {}
    for name, x, v in zip(
        ("low", "high", "independent", "mid"), points, values, strict=True
    ):
        oracle = best(v)
        rows[name] = {
            "overlap": Q(x, 256),
            "oracleRule": RULES[oracle],
            "oracle": v[oracle],
            "skip": v[skip],
            "assume": v[assume],
            "single": v[single],
            "mix": blend(v, *mix),
        }
    return {
        "input": [d, e, h, c],
        "points": rows,
        "skip": RULES[skip],
        "assume": RULES[assume],
        "single": RULES[single],
        "mix": [RULES[mix[0]], RULES[mix[1]], mix[2]],
        "singleFloor": safe,
        "mixFloor": floor,
        "assumeFloor": min(low[assume], high[assume]),
    }


def study():
    summary = {"conditions": 0, "failsEither": 0, "failsBoth": 0, "lowerBoundChecks": 0}
    examples = {}
    endpoints = {
        k: {"fails": 0, "assumeBelowOracle": 0, "singleBelowOracle": 0}
        for k in ("low", "high")
    }

    def track(key, delta):
        if delta > summary.get(key, Q(0)):
            summary[key] = delta
            examples[key] = row
        summary.setdefault(key, Q(0))

    for args in product((2, 3, 4), RATES, RATES, (1, 8)):
        row = evaluate(*args)
        summary["conditions"] += 1
        summary["lowerBoundChecks"] += 4
        failures = 0
        for key, stat in endpoints.items():
            pt = row["points"][key]
            failed = pt["assume"] < pt["skip"]
            failures += failed
            stat["fails"] += failed
            stat["assumeBelowOracle"] += pt["assume"] < pt["oracle"]
            stat["singleBelowOracle"] += pt["single"] < pt["oracle"]
            for name, diff in (
                ("MaxLoss", pt["skip"] - pt["assume"]),
                ("MaxGain", pt["assume"] - pt["skip"]),
                ("MaxRegret", pt["oracle"] - pt["assume"]),
            ):
                track(key + name, diff)
        summary["failsEither"] += failures > 0
        summary["failsBoth"] += failures == 2
        for key, gain in (
            ("singleOverSkip", row["singleFloor"] - row["points"]["low"]["skip"]),
            ("singleOverAssume", row["singleFloor"] - row["assumeFloor"]),
            ("mixOverSingle", row["mixFloor"] - row["singleFloor"]),
        ):
            summary[key] = summary.get(key, 0) + (gain > 0)
            track(key + "Max", gain)
    n = summary["conditions"]
    for stat in endpoints.values():
        stat["failureRate"] = Q(stat["fails"], n)
    summary["endpoints"] = endpoints
    summary["endpointFailureRate"] = Q(
        sum(z["fails"] for z in endpoints.values()), 2 * n
    )
    return {
        "summary": summary,
        "examples": examples,
        "note": "Inputs d/8, e/16, h/16, cost/64. Read suffix gives answers for responses 0 then 1. Mixture probability applies to the first rule. Marginal errors are given, not learned from unlabelled reports.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, separators=(",", ":"), sort_keys=True))
