"""ANTIMONY. Select fresh source probes before or after seeing the current reports."""

import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import lcm
from typing import NamedTuple

import rtm_repair_memodaydory_radon as r

COST = F(1, 128)
ACTIONS = "NPC"
TRUTH = tuple((a, b, a * b, w) for a, b, w in r.TRUTH)
ANSWERS = tuple(product(r.SIGNS, repeat=4))
# An omitted letter means stop. Shorter prefixes win ties at each depth.
FIXED = tuple(
    "".join(ACTIONS[i] for i in plan)
    for plan in sorted(
        plan for n in range(3) for plan in combinations_with_replacement(range(3), n)
    )
)


def transition(old, alpha=F(1, 8), beta=F(1, 4)):
    return tuple(
        sum(
            value * (1 - alpha if h == h0 else alpha) * (1 - beta if d == d0 else beta)
            for value, (h0, d0) in zip(old, r.STATES, strict=True)
        )
        for h, d in r.STATES
    )


@lru_cache(None)
def observe(weights, action, sign):
    return tuple(
        value * (1 + sign * r.sensor(action, h, d)) / 2
        for value, (h, d) in zip(weights, r.STATES, strict=True)
    )


class Score(NamedTuple):
    """Unnormalized masses. N/P/C count additional pairs, not earlier history."""

    mass: F
    hit: F
    joint: F
    invalid: F
    N: F = F(0)
    P: F = F(0)
    C: F = F(0)

    @property
    def calls(self):
        return self.N + self.P + self.C

    def net(self, goal):
        return getattr(self, goal) - COST * self.calls

    def describe(self, goal):
        return dict(self._asdict(), calls=self.calls, net=self.net(goal))


def add(parts):
    return Score(*(sum(col) for col in zip(*parts, strict=True)))


def branch(action, children):
    total = add(children)
    return total._replace(**{action: getattr(total, action) + total.mass})


def decode(masses, goal):
    # Clear denominators once. The marginal reward has one extra factor of 1/4.
    scale = lcm(*(v.denominator for v in masses))
    raw = tuple(v.numerator * (scale // v.denominator) for v in masses)
    truth = dict(zip(TRUTH, raw, strict=True))
    total = sum(raw)
    plus = [sum(v for answer, v in truth.items() if answer[q] == 1) for q in range(4)]

    def rank(answer):
        hit = sum(p if a == 1 else total - p for a, p in zip(answer, plus, strict=True))
        joint = truth.get(answer, 0)
        return (hit, joint, answer) if goal == "hit" else (joint, hit, answer)

    first, second, selection = max(map(rank, ANSWERS))
    hit, joint = (first, second) if goal == "hit" else (second, first)
    mass = F(total, scale)
    return selection, Score(
        mass,
        F(hit, 4 * scale),
        F(joint, scale),
        mass if selection not in truth else F(0),
    )


@lru_cache(None)
def distribution(weights, case):
    return r.expand(weights, *case)


@lru_cache(None)
def terminal(weights, case, goal):
    # Integrate the target likelihood exactly once. For a policy with access
    # to X,Y,J, this already weights every branch by the probability of its
    # reports. For the history-only policy, sum before choosing the action.
    if case is None:
        return add(terminal(weights, c, goal) for c in r.TARGETS)
    return decode(distribution(weights, case), goal)[1]


@lru_cache(None)
def fixed(weights, plan, goal):
    if not plan:
        return terminal(weights, None, goal)
    action = plan[0]
    return branch(
        action,
        (fixed(observe(weights, action, sign), plan[1:], goal) for sign in r.SIGNS),
    )


@lru_cache(None)
def optimize(weights, case, goal, budget):
    # Code: first action, then the actions after -1 and +1. A dot means stop.
    best, code = terminal(weights, case, goal), "."
    if budget:
        for action in ACTIONS:
            children = [
                optimize(observe(weights, action, sign), case, goal, budget - 1)
                for sign in r.SIGNS
            ]
            score = branch(action, (item[0] for item in children))
            if score.mass != best.mass:
                raise ArithmeticError("branch mass")
            if score.net(goal) > best.net(goal):
                best = score
                code = action + "".join(item[1][0] for item in children)
    return best, code


def adaptive(histories, goal, current):
    cases = r.TARGETS if current else (None,)
    decisions = {}
    first = dict.fromkeys(".NPC", F(0))
    counts = dict.fromkeys(".NPC", 0)
    scores = []
    for history, weights in histories.items():
        codes = []
        for case in cases:
            score, code = optimize(weights, case, goal, 2)
            first[code[0]] += score.mass
            counts[code[0]] += 1
            codes.append(code)
            scores.append(score)
        decisions[history] = codes
    result = add(scores)
    if sum(first.values()) != 1 or not 0 <= result.calls <= 2:
        raise ArithmeticError("probe budget")
    return result, {"first_mass": first, "first_count": counts, "policy": decisions}


def run():
    histories = {
        f"{n}{p}{c}": transition(r.belief(n, 1, p, 1, c))
        for n, p, c in product(range(5), range(2), range(2))
    }
    output = {"cost": COST, "cases": r.TARGETS}
    for goal in ("hit", "joint"):
        plans = {
            plan: add(fixed(w, plan, goal) for w in histories.values())
            for plan in FIXED
        }
        winner = max(plans, key=lambda key: plans[key].net(goal))
        history, before = adaptive(histories, goal, False)
        current, after = adaptive(histories, goal, True)
        scores = {
            "none": plans[""],
            "fixed": plans[winner],
            "history": history,
            "current": current,
        }
        values = [score.net(goal) for score in scores.values()]
        if sorted(values) != values or any(
            s.mass != 1 or s.calls != len(plan) for plan, s in plans.items()
        ):
            raise ArithmeticError("policy nesting or fixed allocations")
        output[goal] = {
            "scores": {k: v.describe(goal) for k, v in scores.items()},
            "best_fixed": winner or ".",
            "plans": {k or ".": v.describe(goal) for k, v in plans.items()},
            "history": before,
            "current": after,
            "current_gain": current.net(goal) - history.net(goal),
        }
    return output


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True))
