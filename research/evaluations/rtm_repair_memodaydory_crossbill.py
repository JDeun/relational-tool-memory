"""CROSSBILL. Deterministic inspection before a reading with uncertain law.

On three outcomes TV equals the largest absolute coordinate difference:
one side of the zero-sum displacement has at most one nonzero entry.
The ambiguity set is the simplex plane clipped by six coordinate bounds.
Each vertex fixes two different coordinates at bounds. Utility is affine
in the law because b is observed after purchasing an inspection. Regret
is the maximum of affine differences against each fixed inspection, so
its maximum, too, is attained at a vertex. The oracle knows the test
distribution but chooses its action before seeing the realized b.
"""

import json
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from typing import NamedTuple

ACTIONS = ("none", "source", "A", "B")
RULES = ("train", "maximin", "minimaxRegret")
MASSES = {
    "uniform": (1, 1, 1),
    "middle": (1, 6, 1),
    "outer": (3, 1, 3),
    "low": (6, 1, 1),
    "high": (1, 1, 6),
}
RADII = (F(1, 8), F(1, 4))
COST = F(1, 64)
ERRORS = (1, 6, 10, 15)


def law(weights):
    return tuple(F(x, sum(weights)) for x in weights)


def tv(p, q):
    return sum(abs(x - y) for x, y in zip(p, q, strict=True)) / 2


@cache
def vertices(center, radius):
    if len(center) != 3 or sum(center) != 1 or min(center) < 0 or radius < 0:
        raise ValueError("invalid TV ball")
    bounds = [(max(F(0), p - radius), min(F(1), p + radius)) for p in center]
    found = set()
    for i, j in combinations(range(3), 2):
        k = 3 - i - j
        for x, y in product(bounds[i], bounds[j]):
            z = 1 - x - y
            if bounds[k][0] <= z <= bounds[k][1]:
                point = [None] * 3
                point[i], point[j], point[k] = x, y, z
                found.add(tuple(point))
    if not found or any(tv(center, p) > radius for p in found):
        raise ArithmeticError("invalid vertex enumeration")
    return tuple(sorted(found))


def utility(q8, a4, b2, error16):
    """Joint signed answer mass, scaled by 8 * 4 * 2 * 16.

    For each response, the optimal hit mass is half of its total mass
    plus half its absolute signed mass. A tie yields the negative answer.
    The other command's response is independent of the selected bit.
    """
    total = 8 * 4 * 2 * 16
    a = (8 - q8) * (2 * a4 - 4) * 2
    b = q8 * (2 * b2 - 2) * 4
    margin = 16 * (a + b)
    # Signed mass of Y for the positive response to each probe.
    source = a * error16 + b * (16 - error16)
    inspect_a = (8 - q8) * 2 * (14 * a4 - 2 * (4 - a4)) + b * (2 + 3 * a4)
    inspect_b = q8 * 4 * (14 * b2 - 2 * (2 - b2)) + a * (2 + 6 * b2)

    def net(positive):
        return F(total + abs(positive) + abs(margin - positive), 2 * total) - COST

    return (
        F(total + abs(margin), 2 * total),
        net(source),
        net(inspect_a),
        net(inspect_b),
    )


def average(table, p):
    return tuple(
        sum(w * v for w, v in zip(p, col, strict=True))
        for col in zip(*table, strict=True)
    )


def best(values):
    return max(range(len(values)), key=values.__getitem__)


class Evaluation(NamedTuple):
    train: tuple
    worst: tuple
    regret: tuple
    choices: tuple
    floor_at: tuple
    regret_at: tuple

    def policy(self, i):
        a = self.choices[i]
        return self.train[a], self.worst[a], self.regret[a]


def evaluate(table, center, radius):
    train = average(table, center)
    laws = vertices(center, radius)
    values = [average(table, p) for p in laws]
    losses = [tuple(max(v) - x for x in v) for v in values]
    floor_at = tuple(
        min(range(len(v)), key=v.__getitem__) for v in zip(*values, strict=True)
    )
    regret_at = tuple(best(v) for v in zip(*losses, strict=True))
    worst = tuple(values[i][j] for j, i in enumerate(floor_at))
    regret = tuple(losses[i][j] for j, i in enumerate(regret_at))
    train_best = best(train)
    choices = train_best, best(worst), min(range(len(regret)), key=regret.__getitem__)
    # The center is feasible even when not a vertex.
    if any(
        w > t or r < train[train_best] - t
        for t, w, r in zip(train, worst, regret, strict=True)
    ):
        raise ArithmeticError("training law outside the certified envelope")
    return Evaluation(
        train,
        worst,
        regret,
        choices,
        tuple(laws[i] for i in floor_at),
        tuple(laws[i] for i in regret_at),
    )


def witness(params, ev):
    q, a, error, name, radius = params
    return {
        "q": F(q, 8),
        "a": F(a, 4),
        "sourceError": F(error, 16),
        "training": name,
        "center": law(MASSES[name]),
        "radius": radius,
        "trainByAction": ev.train,
        "floorByAction": ev.worst,
        "regretByAction": ev.regret,
        "actions": dict(zip(RULES, (ACTIONS[i] for i in ev.choices), strict=True)),
        "witnessByChosenAction": {
            ACTIONS[i]: {"floorAt": ev.floor_at[i], "regretAt": ev.regret_at[i]}
            for i in sorted(set(ev.choices))
        },
    }


PAIRS = {"maximinVsTrain": (1, 0), "minimaxVsTrain": (2, 0), "minimaxVsMaximin": (2, 1)}
METRICS = ("trainNet", "worstNet", "maxRegret")


def summarize(cases):
    n = len(cases)
    out = {
        "conditions": n,
        "allChoicesDifferent": sum(len(set(ev.choices)) == 3 for _, ev in cases),
        "rules": {},
        "comparisons": {},
    }
    for i, rule in enumerate(RULES):
        scores = [ev.policy(i) for _, ev in cases]
        out["rules"][rule] = {
            "actions": {
                act: sum(ev.choices[i] == j for _, ev in cases)
                for j, act in enumerate(ACTIONS)
            },
            "means": {
                k: sum(v) / n
                for k, v in zip(METRICS, zip(*scores, strict=True), strict=True)
            },
            "maxTrainLoss": max(max(ev.train) - ev.policy(i)[0] for _, ev in cases),
            "minWorstNet": min(s[1] for s in scores),
            "maxRegret": max(s[2] for s in scores),
        }
    examples = {}
    for key, (i, j) in PAIRS.items():
        pair = {"actionChanges": sum(ev.choices[i] != ev.choices[j] for _, ev in cases)}
        for k, metric in enumerate(METRICS):
            # Report improvements with positive sign, including regret reduction.
            sign = -1 if k == 2 else 1
            delta = [sign * (ev.policy(i)[k] - ev.policy(j)[k]) for _, ev in cases]
            pair[metric] = {
                "better": sum(d > 0 for d in delta),
                "tie": delta.count(0),
                "worse": sum(d < 0 for d in delta),
                "meanImprovement": sum(delta) / n,
                "largestGain": max(F(0), max(delta)),
                "largestLoss": max(F(0), -min(delta)),
            }
            for label, value in (("gain", max(delta)), ("loss", min(delta))):
                if (label == "gain" and value > 0) or (label == "loss" and value < 0):
                    index = delta.index(value)
                    examples.setdefault(index, []).append(
                        (key, metric, label, abs(value))
                    )
        out["comparisons"][key] = pair
    return out, [
        {"extremes": tags, **witness(*cases[i])} for i, tags in sorted(examples.items())
    ]


def study():
    cases = []
    for q, a, e in product(range(1, 8), range(5), ERRORS):
        table = tuple(utility(q, a, b, e) for b in range(3))
        for name, radius in product(MASSES, RADII):
            ev = evaluate(table, law(MASSES[name]), radius)
            cases.append(((q, a, e, name, radius), ev))
    if len(cases) != 1400:
        raise ArithmeticError("incomplete grid")
    summary, examples = summarize(cases)
    return {
        "summary": summary,
        "examples": examples,
        "byRadius": {
            str(r): summarize([c for c in cases if c[0][-1] == r])[0] for r in RADII
        },
        "vertices": {
            name: {str(r): vertices(law(w), r) for r in RADII}
            for name, w in MASSES.items()
        },
        "actions": ACTIONS,
        "trainingMasses": MASSES,
        "readings": (F(0), F(1, 2), F(1)),
        "cost": COST,
        "note": (
            "Each condition has equal weight. Positive improvement means higher "
            "train or worst net, or lower maximum regret. All nets include cost. "
            "The test-law oracle also chooses before observing b and the response. "
            "Extremes give comparison, metric, direction and magnitude."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
