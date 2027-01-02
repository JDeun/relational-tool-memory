"""BUFFLEHEAD. Ex ante inspection choice with a second probability revealed later.

The four actions buy no observation or one binary response. Every final
decision uses both probability readings and the purchased response. A
command's latent truth is integrated out, never made available to a policy.
All losses are in units of expected correct answers net of inspection cost.
"""

import json
from fractions import Fraction
from functools import cache
from itertools import product
from typing import NamedTuple

MASSES = {
    "uniform": (1, 1, 1),
    "middle": (1, 6, 1),
    "outer": (3, 1, 3),
    "low": (6, 1, 1),
    "high": (1, 1, 6),
}
VALUES = (Fraction(0), Fraction(1, 2), Fraction(1))
COST = Fraction(1, 64)
ACTIONS = ("none", "source", "A", "B")
RULES = ("midpoint", "mean", "informed")
ERRORS = (1, 6, 10, 15)


def best(values):
    """The first maximum implements both registered tie orders."""
    return max(range(len(values)), key=values.__getitem__)


@cache
def utility(q8, error16, a, b):
    """Exact nets by action for a given pair of probability readings.

    Accumulate integer joint masses of (response, answer) under a common
    denominator. Within each response choose the answer of larger mass.
    This also handles anti-correlated and impossible responses.
    """
    an, ad = Fraction(a).as_integer_ratio()
    bn, bd = Fraction(b).as_integer_ratio()
    den = 8 * ad * bd * 16
    joint = [[[0, 0], [0, 0]] for _ in ACTIONS]
    for r, x, y in product((0, 1), repeat=3):
        mass = (q8 if r else 8 - q8) * (an if x else ad - an) * (bn if y else bd - bn)
        answer = y if r else x
        for table, bit, error in zip(
            joint, (0, r, x, y), (0, error16, 2, 2), strict=True
        ):
            table[bit][answer] += mass * (16 - error)
            table[1 - bit][answer] += mass * error
    net = []
    for i, table in enumerate(joint):
        if sum(map(sum, table)) != den:
            raise ArithmeticError("Invalid response mass")
        hit = sum(map(max, table))
        net.append(Fraction(hit, den) - (COST if i else 0))
    return tuple(net)


def average(weights, values):
    return Fraction(
        sum(w * v for w, v in zip(weights, values, strict=True)), sum(weights)
    )


class Choice(NamedTuple):
    actions: tuple
    scores: tuple
    upper: Fraction

    @property
    def values(self):
        return tuple(self.scores[a] for a in self.actions) + (self.upper,)


def given_first(q8, error16, first, x, remaining):
    """Inspect after reading only x. Choose before revealing the other value."""

    def pair(z):
        return utility(q8, error16, z, x) if first else utility(q8, error16, x, z)

    table = [pair(z) for z in VALUES]
    # Average *after* optimizing the final answer within each observed pair.
    # The informed action must still be shared across all remaining readings.
    scores = tuple(average(remaining, column) for column in zip(*table, strict=True))
    upper = average(remaining, map(max, table))
    actions = (best(table[1]), best(pair(average(remaining, VALUES))), best(scores))
    return Choice(actions, scores, upper)


def settle(q8, first, weights):
    """Probability of deciding without a probe or a second reading.

    The negative decision wins the threshold tie. The unknown probability
    enters monotonically and every distribution has both endpoints.
    """
    w = q8 if first else 8 - q8
    return average(weights, ((w * x > 4) == (w * x + 8 - w > 4) for x in VALUES))


def evaluate(q8, error16, first, masses):
    choices = [given_first(q8, error16, first, x, masses[1 - first]) for x in VALUES]
    expected = tuple(
        average(masses[first], column)
        for column in zip(*(c.values for c in choices), strict=True)
    )
    return choices, expected


class Loss:
    def __init__(self):
        self.worse = 0
        self.total = Fraction(0)
        self.maximum = Fraction(0)
        self.example = None

    def add(self, reference, achieved, context):
        delta = reference - achieved
        if delta < 0:
            raise ArithmeticError("A feasible policy exceeded its upper bound")
        self.total += delta
        self.worse += delta > 0
        if delta > self.maximum:
            self.maximum = delta
            self.example = {
                **context,
                "net": achieved,
                "benchmark": reference,
                "regret": delta,
            }

    def summary(self, count):
        return {
            "worse": self.worse,
            "meanRegret": self.total / count,
            "maxRegret": self.maximum,
        }


def comparisons():
    return {
        f"{rule}Vs{benchmark}": Loss()
        for rule in RULES
        for benchmark in ("Informed", "Both")
        if not (rule == "informed" and benchmark == "Informed")
    }


def add_losses(stats, values, context):
    for i, rule in enumerate(RULES):
        if i < 2:
            stats[rule + "VsInformed"].add(values[2], values[i], context)
        stats[rule + "VsBoth"].add(values[3], values[i], context)


class Order:
    def __init__(self):
        self.conditions = 0
        self.given = comparisons()
        self.expected = comparisons()
        self.diff = [0, 0]
        self.uplift = [0, 0, 0]

    def add(self, choices, values, context):
        self.conditions += 1
        add_losses(self.expected, values, context)
        self.uplift[(values[1] > values[0]) - (values[1] < values[0]) + 1] += 1
        for x, choice in zip(VALUES, choices, strict=True):
            for i in (0, 1):
                self.diff[i] += choice.actions[i] != choice.actions[2]
            example = {
                **context,
                "firstValue": x,
                "actions": [ACTIONS[i] for i in choice.actions],
                "netByAction": choice.scores,
            }
            add_losses(self.given, choice.values, example)

    def report(self):
        n = self.conditions
        stats = {
            "conditions": n,
            "firstValues": 3 * n,
            "actionsDifferentFromInformed": dict(
                zip(RULES[:2], self.diff, strict=True)
            ),
            "midpointTieMean": self.uplift,
            "givenFirst": {k: v.summary(3 * n) for k, v in self.given.items()},
            "expected": {k: v.summary(n) for k, v in self.expected.items()},
        }
        examples = {
            "givenFirst": {k: v.example for k, v in self.given.items()},
            "expected": {k: v.example for k, v in self.expected.items()},
        }
        return stats, examples


def study():
    orders = {"A": Order(), "B": Order(), "all": Order()}
    losses = {
        k: Loss()
        for k in (
            "likely",
            "settle",
            "bestVsBoth",
            "likelyVsBoth",
            "settleVsBoth",
            "firstA",
            "firstB",
        )
    }
    better = [0, 0, 0]
    different = 0
    for q, e, a, b in product(range(1, 8), ERRORS, MASSES, MASSES):
        masses = (MASSES[a], MASSES[b])
        context = {
            "q": Fraction(q, 8),
            "sourceError": Fraction(e, 16),
            "distributions": [a, b],
        }
        nets = []
        for first, name in enumerate(("A", "B")):
            choices, values = evaluate(q, e, first, masses)
            for group in (orders[name], orders["all"]):
                group.add(
                    choices, values, {**context, "first": name, "expectedNets": values}
                )
            nets.append(values)
        if nets[0][3] != nets[1][3]:
            raise ArithmeticError("Both-known expectation depends on first order")
        upper = nets[0][3]
        informed = (nets[0][2], nets[1][2])
        optimum = best(informed)
        rates = tuple(settle(q, i, w) for i, w in enumerate(masses))
        likely = int(q > 4)
        early = best(rates)
        better[1 + (informed[1] > informed[0]) - (informed[1] < informed[0])] += 1
        different += likely != early
        witness = {
            **context,
            "informedNets": informed,
            "settleRates": rates,
            "optimal": "AB"[optimum],
        }
        losses["bestVsBoth"].add(upper, informed[optimum], witness)
        for k, v in zip(("firstA", "firstB"), informed, strict=True):
            losses[k].add(informed[optimum], v, witness)
        for method, chosen in (("likely", likely), ("settle", early)):
            witness2 = {**witness, "chosen": "AB"[chosen]}
            losses[method].add(informed[optimum], informed[chosen], witness2)
            losses[method + "VsBoth"].add(upper, informed[chosen], witness2)
    n = sum(better)
    if n != 700 or orders["all"].conditions != 2 * n:
        raise ArithmeticError("Unmatched first orders")
    reports = {k: v.report() for k, v in orders.items()}
    return {
        "summary": {
            "order": {k: v[0] for k, v in reports.items()},
            "selection": {
                "conditions": n,
                "betterATieB": better,
                "differentChoices": different,
                **{k: v.summary(n) for k, v in losses.items()},
            },
        },
        "examples": {
            "order": {k: v[1] for k, v in reports.items()},
            "selection": {k: v.example for k, v in losses.items()},
        },
        "masses": MASSES,
        "actions": ACTIONS,
        "rules": RULES,
        "expectedOrder": (*RULES, "both"),
        "cost": COST,
        "readings": VALUES,
        "givenFirstWeight": "equal across first-value strata",
        "expectedWeight": "first reading distribution within each condition",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
