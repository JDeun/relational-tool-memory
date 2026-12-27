"""OYSTERCATCHER: sequential threshold decisions with a hidden common factor."""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod

BASE = (7, 6, 4, 3, 1)
THRESHOLD = 3


def joint(base, signs):
    """Unnormalized masses on complete votes. Mix the factor only once."""
    assert len(base) == len(signs)
    conditional = [
        tuple(p + z * s for p, s in zip(base, signs, strict=True)) for z in (-1, 1)
    ]
    assert all(0 <= p <= 8 for ps in conditional for p in ps)
    masses = {}
    for votes in product((0, 1), repeat=len(base)):
        masses[votes] = sum(
            prod(p if x else 8 - p for p, x in zip(ps, votes, strict=True))
            for ps in conditional
        )
    assert sum(masses.values()) == 2 * 8 ** len(base)
    return masses


def ranked(remaining, need, weights):
    return sorted(remaining, key=lambda i: (-weights[i], i))[need - 1]


def compare(masses, threshold, estimates):
    """Bellman recursion on partial ballots, never on a revealed latent state.

    Costs are joint mass times remaining reads. Keeping even zero-mass ballots
    forces all policies to preserve the decision on impossible histories too.
    """
    n = len(estimates)
    total = sum(masses.values())
    root = (-1,) * n
    actions = {}
    witnesses = {}

    @cache
    def solve(history):
        remaining = tuple(i for i, v in enumerate(history) if v == -1)
        need = threshold - history.count(1)
        if need <= 0 or need > len(remaining):
            return (0, 0, 0)
        compatible = [
            (votes, mass)
            for votes, mass in masses.items()
            if all(h == -1 or h == v for h, v in zip(history, votes, strict=True))
        ]
        weight = sum(mass for _, mass in compatible)
        yes = {i: sum(mass * votes[i] for votes, mass in compatible) for i in remaining}
        marginal = ranked(remaining, need, estimates)
        posterior = ranked(remaining, need, yes)
        costs = {}
        for i in remaining:
            left, right = (
                solve(history[:i] + (vote,) + history[i + 1 :]) for vote in (0, 1)
            )
            costs[i] = tuple(weight + a + b for a, b in zip(left, right, strict=True))
        optimal = min(remaining, key=lambda i: costs[i][2])
        actions[history] = marginal, posterior, optimal
        for j, i in enumerate((marginal, posterior)):
            regret = costs[i][2] - costs[optimal][2]
            if regret > 0:
                witnesses[history, j] = {
                    "history": history,
                    "need": need,
                    "posterior": {str(k): F(yes[k], weight) for k in remaining},
                    "chosen": i,
                    "optimal": optimal,
                    "extra_if_optimal_afterward": F(regret, weight),
                }
        return costs[marginal][0], costs[posterior][1], costs[optimal][2]

    costs = solve(root)
    result = {}
    for j, name in enumerate(("initial", "posterior", "optimal")):
        actual = mismatches = 0
        witness = None
        for votes, mass in masses.items():
            history = root
            while history in actions:
                if mass and witness is None:
                    witness = witnesses.get((history, j))
                i = actions[history][j]
                assert history[i] == -1
                history = history[:i] + (votes[i],) + history[i + 1 :]
                actual += mass
            mismatches += (history.count(1) >= threshold) != (sum(votes) >= threshold)
        assert mismatches == 0 and actual == costs[j]
        assert (witness is not None) == (actual > costs[2])
        result[name] = {
            "mean_reads": F(actual, total),
            "extra_reads": F(actual - costs[2], total),
            "first": actions[root][j],
            "mismatches": mismatches,
            "witness": witness,
        }
    solve.cache_clear()
    return result


def study():
    rows = {}
    for signs in product((-1, 1), repeat=len(BASE)):
        key = "".join("+" if s > 0 else "-" for s in signs)
        rows[key] = compare(joint(BASE, signs), THRESHOLD, BASE)
    independent = joint(BASE, (0,) * len(BASE))
    return {
        "rows": rows,
        "suboptimal": {
            policy: [
                key for key, case in rows.items() if case[policy]["extra_reads"] > 0
            ]
            for policy in ("initial", "posterior")
        },
        "independent_correct": compare(independent, THRESHOLD, BASE),
        "independent_reversed": compare(independent, THRESHOLD, BASE[::-1]),
        "ballots_checked_per_policy": len(independent),
        "unread": -1,
        "first_index": 0,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
