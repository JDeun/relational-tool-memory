"""TRIPODFISH. Exact causal switching under a limited number of changes."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations
from typing import NamedTuple

TYPES = (0, 1, 2)
HORIZON = 8
BUDGET = 2
THRESHOLDS = (Q(), Q(1, 4), Q(1, 2))
SCALE = 8 * 32


def observe(weights, z):
    return tuple(w * (6 if j == z else 1) for j, w in enumerate(weights))


def advance(weights):
    # Self-transition 30/32, each other branch 1/32.
    total = sum(weights)
    return tuple(total + 29 * w for w in weights)


def mode(weights, current):
    high = max(weights)
    return current if weights[current] == high else weights.index(high)


def threshold(weights, current, level):
    winner = mode(weights, current)
    gain = weights[winner] - weights[current]
    return (
        winner
        if gain > 0 and gain * level.denominator >= level.numerator * sum(weights)
        else current
    )


class Score(NamedTuple):
    hits: int
    changes: int


class Model:
    def __init__(self, horizon):
        if horizon < 1:
            raise ValueError("positive length required")
        self.horizon = horizon
        self.den = 3 * SCALE**horizon
        # Keep the memoized recursion local to this horizon.
        self.filtered = cache(self.filtered)
        self.predictive = cache(self.predictive)
        self.choices = cache(self.choices)
        self.optimal = cache(self.optimal)

    def filtered(self, path):
        # Posterior after the final receipt of path; no transition yet.
        return observe(self.predictive(path[:-1]), path[-1])

    def predictive(self, path):
        if not path:
            return (1, 1, 1)
        return advance(self.filtered(path))

    def multiplier(self, path):
        return SCALE ** (self.horizon - len(path))

    def probability_mass(self, path):
        return sum(self.predictive(path)) * self.multiplier(path)

    def choices(self, path, current, left):
        # This decision follows the last observation in path. Values for all
        # permissible next labels use the same unnormalized probability mass.
        if not path or len(path) >= self.horizon:
            raise ValueError("no intermediate decision")
        options = []
        for action in TYPES:
            cost = int(action != current)
            if cost <= left:
                later = self.optimal(path, action, left - cost)
                value = Score(
                    later.hits, later.changes + cost * self.probability_mass(path)
                )
                options.append((action, value))
        # An equal reward always retains the current prediction if possible.
        return tuple(sorted(options, key=lambda v: (-v[1].hits, v[0] != current, v[0])))

    def optimal(self, path, current, left):
        """Reward from next prediction onward, weighted by this prefix's mass."""
        if len(path) >= self.horizon:
            return Score(0, 0)
        hits = self.predictive(path)[current] * self.multiplier(path)
        changes = 0
        if len(path) + 1 < self.horizon:
            for z in TYPES:
                _, branch = self.choices(path + (z,), current, left)[0]
                hits += branch.hits
                changes += branch.changes
        return Score(hits, changes)

    def evaluation(self, rule, budget, inspect=False):
        """Independently integrate over all words. Truth enters scoring only.

        The scorer carries the cumulative hit mass for each latent type, so
        it can sum over true trajectories without supplying labels to rule.
        """
        leaves = mass = hits = changes = 0
        deferred = strict = 0
        witnesses = []

        def walk(path, current, left, weights, credit):
            nonlocal leaves, mass, hits, changes, deferred, strict
            if len(path) == self.horizon:
                leaves += 1
                mass += sum(weights)
                hits += sum(credit)
                changes += (budget - left) * sum(weights)
                return
            earned = tuple(
                c + w * (j == current)
                for j, (c, w) in enumerate(zip(credit, weights, strict=True))
            )
            for z in TYPES:
                child = path + (z,)
                new = advance(observe(weights, z))
                score = advance(observe(earned, z))
                action = current
                if len(child) < self.horizon:
                    action = rule(child, current, left)
                    if action not in TYPES or int(action != current) > left:
                        raise ArithmeticError("invalid prediction change")
                    if inspect and left and action == current:
                        post = self.filtered(child)
                        winner = mode(post, current)
                        if post[winner] > post[current]:
                            branch = self.choices(child, current, left)
                            best_change = max(v.hits for k, v in branch if k != current)
                            gap = branch[0][1].hits - best_change
                            if branch[0][0] != current or gap < 0:
                                raise ArithmeticError("incorrect deferral")
                            prob = self.probability_mass(child)
                            deferred += prob
                            strict += prob * int(gap > 0)
                            witnesses.append(
                                {
                                    "reports": child,
                                    "kept": current,
                                    "available": left,
                                    "mode": winner,
                                    "prefix_probability": Q(prob, self.den),
                                    "filtered_advantage": Q(
                                        post[winner] - post[current], sum(post)
                                    ),
                                    "next_hit_advantage_if_changed": Q(
                                        new[winner] - new[current], sum(new)
                                    ),
                                    "remaining_hits_if_kept": Q(
                                        branch[0][1].hits, prob
                                    ),
                                    "remaining_hits_best_change": Q(best_change, prob),
                                    "strict_keep_advantage": Q(gap, prob),
                                }
                            )
                walk(child, action, left - int(action != current), new, score)

        walk((), 0, budget, (1, 1, 1), (0, 0, 0))
        if leaves != 3**self.horizon or mass != self.den:
            raise ArithmeticError("incomplete report tree")
        if inspect and Score(hits, changes) != self.optimal((), 0, budget):
            raise ArithmeticError("backward and forward totals disagree")
        result = {"hits": Q(hits, mass), "changes": Q(changes, mass)}
        if inspect:
            result["deferrals"] = {
                "prefixes": len(witnesses),
                "strict_prefixes": sum(
                    r["strict_keep_advantage"] > 0 for r in witnesses
                ),
                "expected_count": Q(deferred, mass),
                "expected_strict_count": Q(strict, mass),
                "example": max(
                    witnesses, key=lambda r: r["strict_keep_advantage"], default=None
                ),
            }
        return result

    def scheduled(self, times):
        def action(path, current, left):
            if len(path) not in times or not left:
                return current
            return mode(self.filtered(path), current)

        return self.evaluation(action, len(times))

    def gated(self, level, budget):
        def action(path, current, left):
            return threshold(self.filtered(path), current, level) if left else current

        return self.evaluation(action, budget)

    def adaptive(self, budget):
        def action(path, current, left):
            return self.choices(path, current, left)[0][0]

        return self.evaluation(action, budget, inspect=True)


def audit():
    model = Model(HORIZON)
    adaptive = model.adaptive(BUDGET)
    budgets = [
        times for n in range(BUDGET + 1) for times in combinations(range(1, HORIZON), n)
    ]
    scheduled = [{"times": t, **model.scheduled(t)} for t in budgets]
    peak = max(r["hits"] for r in scheduled)
    best = [r for r in scheduled if r["hits"] == peak]
    gated = {str(t): model.gated(t, BUDGET) for t in THRESHOLDS}
    free = model.scheduled(tuple(range(1, HORIZON)))
    if free["hits"] < adaptive["hits"] or adaptive["hits"] < max(
        peak, *(r["hits"] for r in gated.values())
    ):
        raise ArithmeticError("violation of nested feasible policy sets")
    return {
        "length": HORIZON,
        "words": 3**HORIZON,
        "budget": BUDGET,
        "adaptive": adaptive,
        "thresholds": gated,
        "unlimited": free,
        "best_fixed": best,
        "fixed_schedule_count": len(scheduled),
        "fixed_schedules": scheduled,
        "adaptive_minus_best_fixed": adaptive["hits"] - peak,
        "adaptive_minus_threshold": {
            k: adaptive["hits"] - v["hits"] for k, v in gated.items()
        },
        "unlimited_minus_adaptive": free["hits"] - adaptive["hits"],
        "note": "All hits and actual label changes are expected counts. Times are completed observations. Thresholds compare filtered probabilities before transition. A tie retains the current label, then prefers the smallest index. A deferral has a strictly better immediate label and budget remaining.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )
