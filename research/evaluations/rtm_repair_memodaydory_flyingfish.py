"""FLYINGFISH. Compare three acquisition objectives on primitive integer rays."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import gcd
from typing import NamedTuple

import rtm_repair_memodaydory_kingfish as k

VARIANCES = (Q(1, 4), Q(1), Q(4))
FEES = (Q(), Q(1, 16), Q(1, 8), Q(1, 4))
OBJECTIVES = ("mse", "individual", "joint")
NAMES = ("stop", "e1", "e2", "e3")
ACTIONS = (None, (1, 0, 0), (0, 1, 0), (0, 0, 1))


def direction(q):
    """Canonical integer representative, without scale or antipodal duplication."""
    divisor = gcd(*q)
    if not divisor:
        raise ValueError("undefined zero direction")
    if next(x for x in q if x) < 0:
        divisor = -divisor
    return tuple(x // divisor for x in q)


def questions():
    raw = product(range(-2, 3), repeat=3)
    unique = sorted({direction(q) for q in raw if any(q)})
    # Of the 124 nonzero triples, 26 have a common factor two.
    if len(unique) != (124 - 26) // 2:
        raise ArithmeticError("direction count")
    return unique


def mse(q, a, variance):
    """Squared error of the conditional mean, averaged before any reading."""
    if a is None:
        return Q(1)
    return 1 - Q(k.dot(q, a) ** 2, k.dot(q, q) * k.dot(a, a)) / (1 + variance)


class Values(NamedTuple):
    mse: Q
    individual: float
    joint: float


def values(pair, variance):
    # Use KINGFISH's formulas, not its question or study tables.
    x, y = pair
    c = k.moment(x, y)
    result = []
    for a in ACTIONS:
        u, v = (k.moment(q, a, float(variance)) for q in pair)
        frontier = k.optimize(k.outcomes(c, u, v, a is not None))
        loss = mse(x, a, variance) + mse(y, a, variance)
        result.append(Values(loss, frontier.individual, frontier.pair))
    return result


def ranking(utilities):
    """Each tie tier is within tolerance of the best remaining action."""
    left = list(range(len(utilities)))
    tiers = []
    while left:
        picks = k.best([utilities[i] for i in left])
        tier = tuple(left[i] for i in picks)
        tiers.append(tier)
        left = [i for i in left if i not in tier]
    return tuple(tiers)


def utilities(arms, fee):
    # Negate the error so all rankings maximize. Only one paid measurement.
    return {
        name: tuple(
            (-v.mse if name == "mse" else getattr(v, name)) - (fee if i else 0)
            for i, v in enumerate(arms)
        )
        for name in OBJECTIVES
    }


def regrets(target, chosen):
    """Reoptimize the target readout for each alternative action.

    Return loss under prescribed tie order and the best possible resolution
    of the competing objective's ties, respectively.
    """
    peak = max(target)
    return tuple(
        float(k.gap(peak, x))
        for x in (target[chosen[0]], max(target[i] for i in chosen))
    )


def witness(pair, variance, fee, utility, tiers, goal, control):
    return {
        "questions": pair,
        "noise_variance": str(variance),
        "fee": str(fee),
        "goal": goal,
        "control": control,
        "goal_actions": [NAMES[i] for i in tiers[goal][0]],
        "control_actions": [NAMES[i] for i in tiers[control][0]],
        "ordered_and_best_tie_losses": regrets(utility[goal], tiers[control][0]),
        "values_by_action": {
            name: [float(-v if name == "mse" else v) for v in scores]
            for name, scores in utility.items()
        },
    }


class Summary:
    def __init__(self):
        self.cases = 0
        self.ranks = {name: Counter() for name in OBJECTIVES}
        self.disjoint = Counter()
        self.changed = Counter()
        self.no_common = 0
        self.maxima = {}

    def add(self, pair, variance, fee, utility, tiers):
        self.cases += 1
        for name, ranks in tiers.items():
            self.ranks[name][ranks] += 1
        winners = {name: ranks[0] for name, ranks in tiers.items()}
        self.no_common += not set.intersection(*(set(ids) for ids in winners.values()))
        for left, right in combinations(OBJECTIVES, 2):
            label = left + "_vs_" + right
            self.disjoint[label] += set(winners[left]).isdisjoint(winners[right])
            self.changed[label] += winners[left][0] != winners[right][0]
        for goal, control in permutations(OBJECTIVES, 2):
            label = goal + "_using_" + control
            for i, loss in enumerate(regrets(utility[goal], winners[control])):
                key = (label, i)
                if key not in self.maxima or loss > self.maxima[key][0] + k.TOL:
                    self.maxima[key] = (
                        loss,
                        witness(pair, variance, fee, utility, tiers, goal, control)
                        if loss > 0
                        else None,
                    )

    def export(self):
        rankings = {}
        for name, hist in self.ranks.items():
            rankings[name] = {
                ">".join("=".join(NAMES[i] for i in tier) for tier in ranks): count
                for ranks, count in hist.items()
            }
        maxima = {}
        for (key, i), (loss, example) in self.maxima.items():
            maxima.setdefault(key, {})[("ordered", "best_tie")[i]] = {
                "loss": loss,
                "example": example,
            }
        return {
            "cases": self.cases,
            "rank_counts": rankings,
            "different_first": dict(self.changed),
            "disjoint": dict(self.disjoint),
            "no_common_to_three": self.no_common,
            "max_loss": maxima,
        }


def audit():
    rays = questions()
    combined = Summary()
    groups = []
    for variance in VARIANCES:
        by_fee = {fee: Summary() for fee in FEES}
        for pair in combinations(rays, 2):
            arms = values(pair, variance)
            for fee, stats in by_fee.items():
                utility = utilities(arms, fee)
                tiers = {name: ranking(scores) for name, scores in utility.items()}
                for accumulator in (stats, combined):
                    accumulator.add(pair, variance, fee, utility, tiers)
        groups.extend(
            {"noise_variance": str(variance), "fee": str(fee), **stats.export()}
            for fee, stats in by_fee.items()
        )
    return {
        "directions": rays,
        "pairs": len(rays) * (len(rays) - 1) // 2,
        "action_order": NAMES,
        "tolerance": k.TOL,
        "groups": groups,
        "combined": combined.export(),
        "note": "Ranks run best to worst. MSE is the sum of two posterior variances plus one fee, minimized. Individual and joint sign rewards subtract one fee. Each loss changes only the action and reoptimizes the target readout. best_tie allows any optimal control action.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
