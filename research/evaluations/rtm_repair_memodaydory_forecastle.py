"""FORECASTLE. Separate learning an error rate from changing a binary decision."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb
from typing import NamedTuple

GRID = tuple(product((Q(i, 8) for i in range(1, 8)), (Q(i, 8) for i in range(4))))
ACTIONS = ("stop", "Z", "E")
COSTS = (Q(1, 128), Q(1, 32))
BASE = {pair: Q(1, len(GRID)) for pair in GRID}


def q(p, e):
    return e + (1 - 2 * e) * p


class Score(NamedTuple):
    hit: Q
    brier: Q
    pMSE: Q
    eMSE: Q
    changed: Q


def combine(items):
    return Score(*(sum(field) for field in zip(*items, strict=True)))


def means(masses):
    total = sum(masses.values())
    return tuple(sum(pair[i] * w for pair, w in masses.items()) / total for i in (0, 1))


def terminal(masses, old, fixed=None):
    """Return joint contributions. The future target never appears as evidence."""
    p_hat, e_hat = means(masses) if fixed is None else fixed
    answer = int(p_hat > Q(1, 2))

    def contribution(p, e, weight):
        return Score(
            weight * (p if answer else 1 - p),
            weight * (p * (1 - p_hat) ** 2 + (1 - p) * p_hat**2),
            weight * (p - p_hat) ** 2,
            weight * (e - e_hat) ** 2,
            weight * int(answer != old),
        )

    return combine(contribution(p, e, w) for (p, e), w in masses.items())


def audit(masses, action, old):
    if action not in ("Z", "E"):
        raise ValueError("Unknown channel")
    children = [{}, {}]
    for (p, e), weight in masses.items():
        rate = q(p, e) if action == "Z" else e
        for child, prob in zip(children, (1 - rate, rate), strict=True):
            if weight * prob:
                child[p, e] = weight * prob
    return combine(terminal(part, old) for part in children if part)


def count_mass(n, j):
    """Joint prior and count mass. Z trials are conditionally iid within a context."""
    if not 0 <= j <= n:
        raise ValueError("Invalid count")
    return {
        (p, e): w * comb(n, j) * q(p, e) ** j * (1 - q(p, e)) ** (n - j)
        for (p, e), w in BASE.items()
    }


def inspect(masses):
    weight = sum(masses.values())
    old = int(means(masses)[0] > Q(1, 2))
    scores = {
        "discard": terminal(masses, old, means(BASE)),
        "stop": terminal(masses, old),
        **{key: audit(masses, key, old) for key in ("Z", "E")},
    }
    noise = sum(w * p * (1 - p) for (p, _), w in masses.items())
    for score in scores.values():
        if score.brier - score.pMSE != noise:
            raise ArithmeticError("Brier decomposition")
    for k in ("Z", "E"):
        a, b = scores[k], scores["stop"]
        if a.hit < b.hit or a.brier > b.brier or a.eMSE > b.eMSE:
            raise ArithmeticError("Observation cannot hurt the Bayes rule")
    return weight, scores


def select(mass, scores, cost, goal):
    if goal not in ("hit", "brier"):
        raise ValueError("Unknown goal")

    def value(action):
        choice = scores[action]
        reward = choice.hit if goal == "hit" else -choice.brier
        return reward - (cost * mass if action != "stop" else 0)

    return max(ACTIONS, key=value)


def adaptive(panel, cost, goal):
    selected = {k: [] for k in ACTIONS}
    rates = {k: Q(0) for k in ACTIONS}
    observations = []
    for j, (mass, scores) in enumerate(panel):
        action = select(mass, scores, cost, goal)
        selected[action].append(j)
        rates[action] += mass
        observations.append(scores[action])
    total = combine(observations)
    charge = cost * (1 - rates["stop"])
    return {
        "counts": selected,
        "rates": rates,
        "checks": 1 - rates["stop"],
        "hit": total.hit,
        "brier": total.brier,
        "changed": total.changed,
        "hitNet": total.hit - charge,
        "brierCost": total.brier + charge,
    }


def identification():
    groups = defaultdict(dict)
    for (p, e), w in BASE.items():
        z = q(p, e)
        if not 0 < z < 1 or (z - e) / (1 - 2 * e) != p:
            raise ArithmeticError("Noninvertible joint law")
        groups[z][p, e] = w
    cases = []
    limits = []
    for z, group in sorted(groups.items()):
        old = int(z > Q(1, 2))
        values = {
            "Z": terminal(group, old),
            "ZplusOneE": audit(group, "E", old),
            "ZE": combine(terminal({pair: w}, old) for pair, w in group.items()),
        }
        limits.append(values)
        cases.append(
            {
                "q": z,
                "pairs": sorted(group),
                "oneE0": len(group),
                "oneE1": sum(e > 0 for _, e in group),
            }
        )
    return {
        "environments": len(BASE),
        "zClasses": len(groups),
        "eClasses": len({e for _, e in BASE}),
        "zeClasses": len({(q(p, e), e) for p, e in BASE}),
        "pairsByZ": cases,
        "limiting": {
            key: combine(item[key] for item in limits)._asdict() for key in limits[0]
        },
    }


def compare(n):
    panel = [inspect(count_mass(n, j)) for j in range(n + 1)]
    if sum(mass for mass, _ in panel) != 1:
        raise ArithmeticError("Incomplete count distribution")
    fixed = {
        a: combine(scores[a] for _, scores in panel)._asdict() for a in panel[0][1]
    }
    strategies = []
    for cost in COSTS:
        hit = adaptive(panel, cost, "hit")
        brier = adaptive(panel, cost, "brier")
        for a in ACTIONS:
            charge = cost if a != "stop" else 0
            if (
                hit["hitNet"] < fixed[a]["hit"] - charge
                or brier["brierCost"] > fixed[a]["brier"] + charge
            ):
                raise ArithmeticError("Adaptive dominance")
        strategies.append({"cost": cost, "hit": hit, "brier": brier})
    return {"n": n, "fixed": fixed, "adaptive": strategies}


def run():
    return {
        "experiment": "FORECASTLE",
        "identification": identification(),
        "rows": [compare(n) for n in (4, 12, 48)],
        "units": "Gross hit and single-coordinate Brier. pMSE and eMSE score the two latent means. Changed is relative to keeping the history. Count sets use j ones in n observations.",
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True, separators=(",", ":")))
