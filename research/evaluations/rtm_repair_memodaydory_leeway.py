"""LEEWAY. Value of b when the single-mode forecast is exactly constant in b."""

import json
from fractions import Fraction
from itertools import combinations

import rtm_repair_memodaydory_bitt as bitt
import rtm_repair_memodaydory_dolphin as dolphin
import rtm_repair_memodaydory_marline as marline
import rtm_repair_memodaydory_towline as towline


def singular_a(pi):
    lines = marline.slopes((0,), pi)["single0"]
    _, (minimum, a) = marline.minima(lines)
    return a if minimum == 0 else None


def inputs(a):
    """Integer weights with common denominator 16 times the denominator of a."""
    n, d = a.numerator, a.denominator
    for b in range(1, 16):
        yield ((d - n) * (16 - b), (d - n) * b, n * (16 - b), n * b)


def cases(pi, current, twice_rho, a):
    before, probes = bitt.matrices((0,), (current,), twice_rho, pi)
    matrices = [before, *(r for pair in probes.values() for r in pair)]
    return [tuple(bitt.apply(r, q) for r in matrices) for q in inputs(a)]


def conflict(plans, unique):
    for (i, left), (j, right) in combinations(enumerate(plans, 1), 2):
        if unique and not (left["uniquePlan"] and right["uniquePlan"]):
            continue
        if set(left["choices"]).isdisjoint(right["choices"]):
            return [{"b": Fraction(i, 16), **left}, {"b": Fraction(j, 16), **right}]
    return None


def pool(rows):
    """Choose once from the sum of equal-mass rows, then replay on every b."""
    if any(row[0] != rows[0][0] for row in rows):
        raise ArithmeticError("Stored forecasts differ")
    plans = [dolphin.decide(row) for row in rows]
    combined = [tuple(map(sum, zip(*branch))) for branch in zip(*rows)]
    policy = dolphin.decide(combined)
    action, *answers = policy["plan"]
    gain = policy["netNumerators"][action]
    scale = policy["denominator"]
    perfect = fixed = replay = 0
    start = 2 * action - 1 if action else 0
    for row, plan in zip(rows, plans):
        perfect += max(plan["netNumerators"])
        # Keep the pooled action but restore b before answering.
        fixed += plan["netNumerators"][action]
        replay += sum(towline.payoff(row[start + i], y) for i, y in enumerate(answers))
        if action:
            replay -= sum(row[0])
    if replay != gain or not perfect >= fixed >= gain:
        raise ArithmeticError("Invalid pooled policy or loss decomposition")
    return {
        "forecast": Fraction(rows[0][0][1], sum(rows[0][0])),
        "disjoint": conflict(plans, False),
        "uniquePlan": conflict(plans, True),
        "values": {
            "fullNet": Fraction(perfect, scale),
            "pooledNet": Fraction(gain, scale),
            "loss": Fraction(perfect - gain, scale),
            "selectionLoss": Fraction(perfect - fixed, scale),
            "terminalLoss": Fraction(fixed - gain, scale),
        },
    }


def condition(steps, twice_rho):
    total = eligible = Fraction(0)
    count = qualifying = 0
    sums = {}
    conflicts = {
        key: {"histories": 0, "probability": Fraction(0), "example": None}
        for key in ("disjoint", "uniquePlan")
    }
    for history, pi, scale in marline.histories(1, steps, twice_rho):
        probability = Fraction(sum(pi), scale)
        total += probability
        count += 1
        a = singular_a(pi)
        if a is None:
            continue
        eligible += probability
        qualifying += 1
        result = pool(cases(pi, int(history[-1]), twice_rho, a))
        for key, value in result["values"].items():
            sums[key] = sums.get(key, 0) + probability * value
        for key, record in conflicts.items():
            if result[key] is None:
                continue
            record["histories"] += 1
            record["probability"] += probability
            if record["example"] is None:
                record["example"] = {
                    "history": history,
                    "pathProbability": probability,
                    "a": a,
                    "forecast": result["forecast"],
                    "pair": result[key],
                }
    if total != 1:
        raise ArithmeticError("Invalid history probabilities")
    conditional = None
    if eligible:
        for record in conflicts.values():
            record["probability"] /= eligible
        conditional = {
            "values": {key: value / eligible for key, value in sums.items()},
            "conflicts": conflicts,
        }
    return {
        "histories": count,
        "eligibleHistories": qualifying,
        "eligibleProbability": eligible,
        "conditional": conditional,
    }


def run():
    return {
        "experiment": "LEEWAY",
        "cost": "1/32",
        "actions": ["stop", "C0", "D"],
        "planOrder": "Action index then answers in signal order.",
        "historyOrder": "Past S/C pairs, then current S.",
        "weighting": "Condition on eligible histories, fix a at the zero slope and average b uniformly over 1/16 through 15/16.",
        "results": {
            str(Fraction(rho, 2)): {n: condition(n, rho) for n in range(2, 5)}
            for rho in (0, 1, 2)
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, separators=(",", ":"), sort_keys=True))
