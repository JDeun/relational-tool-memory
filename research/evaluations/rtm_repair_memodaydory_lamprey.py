"""LAMPREY. Pay for evidence about the relation or about its next prediction."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

NAMES = ("+x", "-x", "+w", "-w")
PRIOR = (Q(9, 16), Q(1, 16), Q(5, 16), Q(1, 16))
COSTS = (Q(1, 128), Q(1, 32), Q(1, 16), Q(1, 8))
# Prefer stopping on a tie, then w=+1, then w=-1. Report every root tie.
CHOICES = (1, -1)
LABEL = {0: "stop", 1: "+", -1: "-"}
RESPONSES = (-1, 1)
HORIZON = 3


class Node(NamedTuple):
    hits: Q
    count: Q
    probe: int
    answer: tuple
    children: tuple

    def net(self, cost):
        return self.hits - cost * self.count

    def tree(self):
        if not self.probe:
            return "."
        return (
            LABEL[self.probe]
            + "("
            + ",".join(branch.tree() for branch in self.children)
            + ")"
        )


@cache
def stop(p, agreement):
    # None requests the identity itself. For prediction the decision can
    # depend on the new inputs. Both signs reverse together if x=-1.
    if agreement is None:
        choice = max(range(4), key=p.__getitem__)
        return Node(p[choice], Q(), 0, (choice,), ())
    same = p[0] + p[2]
    different = p[0] + p[3]
    hits = agreement * max(same, 1 - same) + (1 - agreement) * max(
        different, 1 - different
    )
    decisions = tuple(1 if v >= Q(1, 2) else -1 for v in (same, different))
    return Node(hits, Q(), 0, decisions, ())


@cache
def update(p, w, z):
    if w not in CHOICES or z not in RESPONSES:
        raise ValueError("signed probes only")
    weights = tuple(
        v * (7 if bit == z else 1) for bit, v in zip((1, -1, w, -w), p, strict=True)
    )
    total = sum(weights)
    return total / 8, tuple(v / total for v in weights)


def inspect(p, w, continuation):
    prob = []
    children = []
    for z in RESPONSES:
        mass, new = update(p, w, z)
        prob.append(mass)
        children.append(continuation(new))
    if sum(prob) != 1:
        raise ArithmeticError("not a probability law")
    hits = sum(a * b.hits for a, b in zip(prob, children, strict=True))
    count = 1 + sum(a * b.count for a, b in zip(prob, children, strict=True))
    return Node(hits, count, w, (), tuple(children))


@cache
def fixed(p, schedule, agreement):
    if not schedule:
        return stop(p, agreement)
    return inspect(p, schedule[0], lambda new: fixed(new, schedule[1:], agreement))


@cache
def policy(p, left, agreement, cost, greedy):
    """Return the implemented tree and the criterion used to choose its root."""
    leaf = stop(p, agreement)
    choices = [(leaf, leaf.hits)]
    if left:

        def follow(new):
            return policy(new, left - 1, agreement, cost, greedy)[0][0]

        for w in CHOICES:
            node = inspect(p, w, follow)
            rank = fixed(p, (w,), agreement) if greedy else node
            choices.append((node, rank.net(cost)))
    # Stable sort preserves the declared tie rule.
    return tuple(sorted(choices, key=lambda item: item[1], reverse=True))


def true_sign(index, x, w):
    return (x if index < 2 else w) * (1 if index % 2 == 0 else -1)


def score_leaf(node, index, agreement):
    if agreement is None:
        return Q(node.answer[0] == index)
    value = Q()
    for x, w in product(RESPONSES, repeat=2):
        mass = (agreement if x == w else 1 - agreement) / 2
        prediction = x * node.answer[int(x != w)]
        value += mass * int(prediction == true_sign(index, x, w))
    return value


def paths(node, index, agreement, depth=0, mass=Q(1)):
    # Independent enumeration under the true relation. Never uses posteriors.
    if not node.probe:
        yield mass, mass * score_leaf(node, index, agreement), mass * depth
        return
    correct = true_sign(index, 1, node.probe)
    for response, child in zip(RESPONSES, node.children, strict=True):
        p = Q(7, 8) if response == correct else Q(1, 8)
        yield from paths(child, index, agreement, depth + 1, mass * p)


def verify(node, agreement):
    hits = count = Q()
    cases = 0
    for index, p in enumerate(PRIOR):
        total = Q()
        for mass, success, calls in paths(node, index, agreement):
            total += mass
            hits += p * success
            count += p * calls
            cases += 1
        if total != 1:
            raise ArithmeticError("unbalanced response paths")
    if hits != node.hits or count != node.count:
        raise ArithmeticError("tree differs from latent path sum")
    return cases


def metrics(node, cost):
    return {
        "hits": str(node.hits),
        "calls": str(node.count),
        "net": str(node.net(cost)),
    }


def describe(choices, cost):
    node, best = choices[0]
    return {
        **metrics(node, cost),
        "tree": node.tree(),
        "first": [LABEL[n.probe] for n, value in choices if value == best],
        "criterion": {LABEL[n.probe]: str(value) for n, value in choices},
    }


def study(agreement, cost):
    plans = [
        (s, fixed(PRIOR, s, agreement))
        for n in range(HORIZON + 1)
        for s in product(CHOICES, repeat=n)
    ]
    best = max(node.net(cost) for _, node in plans)
    winners = [
        ("".join(LABEL[w] for w in s) or "stop", node)
        for s, node in plans
        if node.net(cost) == best
    ]
    adaptive, greedy = (
        policy(PRIOR, HORIZON, agreement, cost, flag) for flag in (False, True)
    )
    checked = sum(verify(node, agreement) for _, node in plans)
    checked += sum(verify(node, agreement) for node, _ in adaptive + greedy)
    opt = adaptive[0][0].net(cost)
    if opt < max(best, greedy[0][0].net(cost)):
        raise ArithmeticError("invalid optimum")
    return {
        "prior": metrics(plans[0][1], cost),
        "fixed": {**metrics(winners[0][1], cost), "schedules": [s for s, _ in winners]},
        "adaptive": describe(adaptive, cost),
        "greedy": describe(greedy, cost),
        "adaptive_minus_fixed": str(opt - best),
        "paths_checked": checked,
    }


def aliases(schedule):
    # Equality of full receipt distributions, not a claim of certain recovery.
    groups = {}
    for i, name in enumerate(NAMES):
        target = tuple(true_sign(i, 1, w) for w in schedule)
        law = tuple(
            Q(
                7 ** sum(x == y for x, y in zip(obs, target, strict=True)),
                8 ** len(schedule),
            )
            for obs in product(RESPONSES, repeat=len(schedule))
        )
        if sum(law) != 1 or min(law) <= 0:
            raise ArithmeticError("invalid receipt law")
        groups.setdefault(law, []).append(name)
    return list(groups.values())


def audit():
    schedules = ("+++", "---", "+-")
    groups = {s: aliases(tuple(1 if k == "+" else -1 for k in s)) for s in schedules}
    if [len(groups[k]) for k in schedules] != [2, 2, 4]:
        raise ArithmeticError("wrong aliases")
    cases = {
        label: {str(cost): study(agreement, cost) for cost in COSTS}
        for label, agreement in (
            ("identity", None),
            ("same_1/4", Q(1, 4)),
            ("same_3/4", Q(3, 4)),
        )
    }
    return {
        "cases": cases,
        "aliases": groups,
        "order": NAMES,
        "response_order": RESPONSES,
        "paths_checked": sum(
            z["paths_checked"] for rows in cases.values() for z in rows.values()
        ),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, separators=(",", ":")))
