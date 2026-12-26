"""OAK. Optimize checks by marginalizing the exact sign-level event tree."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import prod
from typing import NamedTuple

SIGNS = (-1, 1)
ACTIONS = "UVPK"
# Positive probabilities of X,Y,R,F,A-error,B-error,C-error,U,V,P,K errors.
LAWS = ((1, 2),) * 3 + (
    (1, 4),
    (7, 8),
    (7, 8),
    (15, 16),
    (13, 16),
    (13, 16),
    (7, 8),
    (15, 16),
)
DEN = prod(d for _, d in LAWS)
PLANS = tuple(sorted(plan for n in range(3) for plan in combinations(range(4), n)))


def event(signs):
    x, y, r, f, a, b, c, u, v, p, k = signs
    first, second = (x * f, y) if r == -1 else (x, y * f)
    observed = (first * a, second * b, x * y * f * c)
    responses = (x * u, y * v, x * y * p, r * k)
    mass = prod(n if s == 1 else d - n for s, (n, d) in zip(signs, LAWS, strict=True))
    return observed, responses, (x, y), mass


def enumerate_law():
    worlds = defaultdict(Counter)
    for signs in product(SIGNS, repeat=len(LAWS)):
        observed, responses, truth, mass = event(signs)
        worlds[observed][responses, truth] += mass
    assert sum(row.total() for row in worlds.values()) == DEN
    return worlds


class Score(NamedTuple):
    mass: int
    matches: int
    joint: int
    counts: tuple

    @property
    def net_units(self):
        return 64 * self.joint - sum(self.counts)

    def metrics(self):
        return {
            "hit": Fraction(self.matches, 3 * self.mass),
            "joint": Fraction(self.joint, self.mass),
            "calls": Fraction(sum(self.counts), self.mass),
            "net": Fraction(self.net_units, 64 * self.mass),
            **{
                name: Fraction(n, self.mass)
                for name, n in zip(ACTIONS, self.counts, strict=True)
            },
        }


def combine(parts, action=None):
    rows = list(parts)
    total = sum(row.mass for row in rows)
    counts = tuple(
        sum(row.counts[i] for row in rows) + (total if i == action else 0)
        for i in range(4)
    )
    return Score(
        total, sum(row.matches for row in rows), sum(row.joint for row in rows), counts
    )


def terminal(truth):
    x, y = max(truth, key=lambda pair: (truth[pair], pair))
    hits = sum(
        weight * ((x == a) + (y == b) + (x * y == a * b))
        for (a, b), weight in truth.items()
    )
    # Each wrong but consistent pair still matches exactly one answer.
    assert hits == truth.total() + 2 * truth[x, y]
    return Score(truth.total(), hits, truth[x, y], (0, 0, 0, 0)), (x, y, x * y)


def evaluate(world):
    """The planner sees only ABC and responses to queries in its history."""

    @lru_cache(None)
    def marginal(seen):
        truth = Counter()
        for (responses, pair), mass in world.items():
            if all(responses[i] == s for i, s in seen):
                truth[pair] += mass
        return truth

    @lru_cache(None)
    def solve(seen, plan):
        # None allows replanning. A tuple commits to its entire remaining list.
        if plan is None or not plan:
            best, prediction = terminal(marginal(seen))
            policy = {"answer": prediction}
        else:
            best = policy = None
        if len(seen) == 2:
            return best, policy
        for i in range(4) if plan is None else plan[:1]:
            if any(i == idx for idx, _ in seen):
                continue
            children = {}
            for sign in SIGNS:
                after = tuple(sorted((*seen, (i, sign))))
                if marginal(after):
                    children[sign] = solve(after, None if plan is None else plan[1:])
            score = combine((child[0] for child in children.values()), i)
            if best is None or score.net_units > best.net_units:
                best = score
                policy = {
                    "action": ACTIONS[i],
                    "branches": {str(s): p for s, (_, p) in children.items()},
                }
        return best, policy

    fixed = {plan: solve((), plan)[0] for plan in PLANS}
    return fixed, solve((), None)


def code(plan):
    return "".join(ACTIONS[i] for i in plan)


def run():
    rows = {
        "".join("+" if s == 1 else "-" for s in abc): evaluate(world)
        for abc, world in sorted(enumerate_law().items())
    }
    fixed = {plan: combine(f[plan] for f, _ in rows.values()) for plan in PLANS}
    choice = max(PLANS, key=lambda p: fixed[p].net_units)
    local = {
        abc: max(PLANS, key=lambda p, f=f: f[p].net_units)
        for abc, (f, _) in rows.items()
    }
    scores = {
        "none": fixed[()],
        "fixed": fixed[choice],
        "context": combine(f[local[abc]] for abc, (f, _) in rows.items()),
        "adaptive": combine(pair[0] for _, pair in rows.values()),
    }
    assert all(s.mass == DEN and sum(s.counts) <= 2 * DEN for s in scores.values())
    values = [s.net_units for s in scores.values()]
    assert values == sorted(values)
    return {
        "scores": {name: s.metrics() for name, s in scores.items()},
        "fixed": code(choice),
        "context": {abc: code(p) for abc, p in local.items()},
        "adaptive": {abc: pair[1] for abc, (_, pair) in rows.items()},
        "fixed_net": {code(p): s.metrics()["net"] for p, s in fixed.items()},
        "atoms": 2 ** len(LAWS),
        "denominator": DEN,
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True))
